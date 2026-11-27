import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


def normalize_channel_minmax(img: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Channel-wise min-max intensity normalization (Eq. 6).
    Args:
        img: Tensor of shape (B, C, H, W).
    Returns:
        Normalized tensor in [0, 1] of shape (B, C, H, W).
    """
    c_min = img.amin(dim=(-2, -1), keepdim=True)
    c_max = img.amax(dim=(-2, -1), keepdim=True)
    return (img - c_min) / (c_max - c_min + eps)


class MulticlassSoftDiceLoss(nn.Module):
    """Multiclass soft Dice loss over ocular classes (Eq. 10)."""

    def __init__(self, num_classes: int = 4, eps: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        intersection = torch.sum(probs * one_hot, dim=(0, 2, 3))
        cardinality = torch.sum(probs + one_hot, dim=(0, 2, 3))
        dice_per_class = (2.0 * intersection + self.eps) / (cardinality + self.eps)
        return 1.0 - dice_per_class.mean()


class SegmentationLoss(nn.Module):
    """Combined pixel-wise cross-entropy and multiclass soft Dice loss: 0.5 L_CE + 0.5 L_Dice (Eq. 10)."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = MulticlassSoftDiceLoss(num_classes=num_classes)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return 0.5 * self.ce(logits, targets.long()) + 0.5 * self.dice(logits, targets)


class SegFormerOcularLocalizer(nn.Module):
    """
    SegFormer-B0 ocular localizer & anatomical descriptor extractor (Section 3.3 & 3.4).
    - Encoder: ImageNet-1K pretrained nvidia/mit-b0
    - Decoder: Randomly initialized All-MLP decoder (decoder_hidden_size=256)
    - Classes: 0=background, 1=sclera, 2=iris, 3=pupil
    """

    def __init__(
        self,
        pretrained_encoder: str = "nvidia/mit-b0",
        num_classes: int = 4,
        tau_q: float = 0.80,
        roi_margin: float = 0.10,
        img_size: int = 224,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.tau_q = tau_q
        self.roi_margin = roi_margin
        self.img_size = img_size

        config = SegformerConfig.from_pretrained(
            pretrained_encoder,
            num_labels=num_classes,
            decoder_hidden_size=256,
        )
        # Initialize MiT-B0 encoder weights and randomly initialize the 256-D MLP decoder
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_encoder,
            config=config,
            ignore_mismatched_sizes=True,
        )

    def forward_logits(self, p_loc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            p_loc: Localization input tensor (B, 3, 224, 224).
        Returns:
            Upsampled segmentation logits of shape (B, 4, 224, 224).
        """
        outputs = self.model(pixel_values=p_loc)
        logits = F.interpolate(
            outputs.logits,
            size=(self.img_size, self.img_size),
            mode="bilinear",
            align_corners=False,
        )
        return logits

    @torch.no_grad()
    def extract_roi_and_geometry(
        self,
        p_loc: torch.Tensor,
        p_feat: torch.Tensor,
        last_valid_bbox: Optional[torch.Tensor] = None,
        is_blink_candidate: Optional[torch.Tensor] = None,
        blink_elapsed_ms: Optional[torch.Tensor] = None,
        tau_blink_ms: float = 150.0,
        eps: float = 1e-6,
    ) -> Dict[str, torch.Tensor]:
        """
        Performs inference-time quality assessment (Eq. 11), causal blink ROI propagation,
        ROI cropping (Eq. 12), and 8-D anatomical geometric extraction (Eqs. 16a-16b).
        """
        B, _, H, W = p_loc.shape
        device = p_loc.device

        logits = self.forward_logits(p_loc)
        probs = F.softmax(logits, dim=1)  # S_t: (B, 4, H, W)
        pred_mask = torch.argmax(probs, dim=1)  # M_t: (B, H, W)
        max_probs = probs.max(dim=1).values  # (B, H, W)

        roi_crops = torch.zeros((B, 3, self.img_size, self.img_size), device=device, dtype=p_feat.dtype)
        geom_desc = torch.zeros((B, 8), device=device, dtype=torch.float32)
        q_scores = torch.full((B,), float("nan"), device=device, dtype=torch.float32)
        m_avail = torch.zeros((B,), device=device, dtype=torch.float32)
        bboxes = torch.zeros((B, 4), device=device, dtype=torch.long)

        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij",
        )

        for b in range(B):
            fg = pred_mask[b] != 0
            fg_count = int(fg.sum().item())

            if fg_count > 0:
                q_val = max_probs[b][fg].mean()
                q_scores[b] = q_val
            else:
                q_val = torch.tensor(float("nan"), device=device)

            valid_geom = (fg_count > 0) and (not torch.isnan(q_val)) and (q_val.item() >= self.tau_q)

            if valid_geom:
                ys, xs = torch.where(fg)
                x1, x2 = xs.min().item(), xs.max().item()
                y1, y2 = ys.min().item(), ys.max().item()
                bw, bh = (x2 - x1 + 1), (y2 - y1 + 1)
                pad_x = int(round(self.roi_margin * bw))
                pad_y = int(round(self.roi_margin * bh))

                bx1 = max(0, x1 - pad_x)
                by1 = max(0, y1 - pad_y)
                bx2 = min(W - 1, x2 + pad_x)
                by2 = min(H - 1, y2 + pad_y)
                bboxes[b] = torch.tensor([bx1, by1, bx2, by2], device=device)
                m_avail[b] = 1.0
            else:
                # Causal blink-closure ROI propagation (up to tau_blink = 150 ms)
                can_propagate = (
                    is_blink_candidate is not None
                    and bool(is_blink_candidate[b].item())
                    and blink_elapsed_ms is not None
                    and float(blink_elapsed_ms[b].item()) <= tau_blink_ms
                    and last_valid_bbox is not None
                    and int((last_valid_bbox[b, 2] - last_valid_bbox[b, 0]).item()) > 0
                )
                if can_propagate:
                    bboxes[b] = last_valid_bbox[b]
                    m_avail[b] = 1.0
                else:
                    m_avail[b] = 0.0
                    continue

            bx1, by1, bx2, by2 = bboxes[b].tolist()
            crop = p_feat[b : b + 1, :, by1 : by2 + 1, bx1 : bx2 + 1]
            roi_crops[b] = F.interpolate(
                crop, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
            ).squeeze(0)

            # Extract 8-D anatomical geometric descriptor g_t within ROI (Eqs. 16a-16b)
            roi_mask = pred_mask[b, by1 : by2 + 1, bx1 : bx2 + 1]
            roi_h, roi_w = roi_mask.shape
            roi_area = float(max(roi_h * roi_w, 1))

            sub_y = grid_y[by1 : by2 + 1, bx1 : bx2 + 1] - by1
            sub_x = grid_x[by1 : by2 + 1, bx1 : bx2 + 1] - bx1

            pupil_m = (roi_mask == 3).float()
            iris_m = (roi_mask == 2).float()
            sclera_m = (roi_mask == 1).float()

            p_sum = pupil_m.sum()
            i_sum = iris_m.sum()
            s_sum = sclera_m.sum()

            x_p = (sub_x * pupil_m).sum() / (p_sum * max(roi_w, 1) + eps)
            y_p = (sub_y * pupil_m).sum() / (p_sum * max(roi_h, 1) + eps)
            x_i = (sub_x * iris_m).sum() / (i_sum * max(roi_w, 1) + eps)
            y_i = (sub_y * iris_m).sum() / (i_sum * max(roi_h, 1) + eps)

            a_p = p_sum / roi_area
            a_i = i_sum / roi_area
            a_s = s_sum / roi_area
            r_pi = a_p / (a_i + a_p + eps)  # Eq. (16b)

            geom_desc[b] = torch.stack([x_p, y_p, x_i, y_i, a_p, a_i, r_pi, a_s])

        return {
            "logits": logits,
            "pred_mask": pred_mask,
            "roi_crops": roi_crops,
            "geom_desc": geom_desc,
            "q_scores": q_scores,
            "m_avail": m_avail,
            "bboxes": bboxes,
        }
