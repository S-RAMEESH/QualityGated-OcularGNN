from typing import Dict, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualStreamOcularFusion(nn.Module):
    """
    Anatomically informed dual-stream spatial feature extractor (Section 3.4, Eqs. 15-19).
    - ConvNeXt-Tiny (768-D) + Swin-Tiny (768-D) + 8-D anatomical geometry -> 1544-D
    - Projection: Linear(1544 -> 256) -> GELU -> LayerNorm -> L2-normalization
    """

    def __init__(
        self,
        pretrained: bool = True,
        geom_dim: int = 8,
        embed_dim: int = 256,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = eps
        self.embed_dim = embed_dim

        # ImageNet-1K pretrained backbones (num_classes=0 outputs 768-D pooled features)
        self.convnext = timm.create_model(
            "convnext_tiny.fb_in1k",
            pretrained=pretrained,
            num_classes=0,
        )
        self.swin = timm.create_model(
            "swin_tiny_patch4_window7_224.ms_in1k",
            pretrained=pretrained,
            num_classes=0,
        )

        in_dim = 768 + 768 + geom_dim  # 1544-D
        self.proj = nn.Linear(in_dim, embed_dim)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(embed_dim)

    def forward_frame(
        self,
        roi_crop: torch.Tensor,
        geom_desc: torch.Tensor,
        return_convnext_spatial: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Extracts normalized 256-D frame-level ocular embedding z_t (Eqs. 15-18).
        Args:
            roi_crop: (N, 3, 224, 224) aligned eye-region crop R_t.
            geom_desc: (N, 8) anatomical geometric descriptor g_t.
            return_convnext_spatial: If True, returns final ConvNeXt spatial feature map (N, 768, 7, 7)
                                     for Grad-CAM++ attribution.
        """
        aux: Dict[str, torch.Tensor] = {}

        # ConvNeXt-Tiny spatial feature map (N, 768, 7, 7) -> GAP -> (N, 768)
        conv_feat_map = self.convnext.forward_features(roi_crop)
        if return_convnext_spatial:
            aux["convnext_spatial"] = conv_feat_map
        h_c = self.convnext.forward_head(conv_feat_map, pre_logits=True)

        # Swin-Tiny -> (N, 768)
        h_s = self.swin(roi_crop)

        # Eq. (17): Concatenation + Linear(1544 -> 256) + GELU + LayerNorm
        fused = torch.cat([h_c, h_s, geom_desc], dim=-1)
        z = self.norm(self.act(self.proj(fused)))

        # Eq. (18): L2 normalization
        z = z / (torch.norm(z, p=2, dim=-1, keepdim=True) + self.eps)
        return z, aux

    def forward_window(
        self,
        roi_window: torch.Tensor,
        geom_window: torch.Tensor,
        m_avail: torch.Tensor,
        return_convnext_spatial: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Assembles chronologically ordered window feature matrix Z_t in R^(B x L x 256) (Eq. 19).
        Zeroes out embeddings for unavailable frames (m_t = 0) without imputing features.
        """
        B, L, C, H, W = roi_window.shape
        flat_roi = roi_window.reshape(B * L, C, H, W)
        flat_geom = geom_window.reshape(B * L, -1)

        flat_z, aux = self.forward_frame(
            flat_roi, flat_geom, return_convnext_spatial=return_convnext_spatial
        )
        z_window = flat_z.view(B, L, self.embed_dim)
        z_window = z_window * m_avail.unsqueeze(-1).float()

        if return_convnext_spatial and "convnext_spatial" in aux:
            _, c_dim, fh, fw = aux["convnext_spatial"].shape
            aux["convnext_spatial"] = aux["convnext_spatial"].view(B, L, c_dim, fh, fw)

        return z_window, aux
