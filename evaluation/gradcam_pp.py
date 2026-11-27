from typing import Dict, Optional

import torch
import torch.nn.functional as F

from models.fusion_backbone import DualStreamOcularFusion
from models.quality_gated_gnn import QualityGatedTemporalGNN


class OcularGradCAMPlusPlus:
    """
    Grad-CAM++ spatial attribution over the final ConvNeXt-Tiny feature map (7x7x768)
    backpropagated from the target class logit y_c of the Quality-Gated GNN
    (Section 2.6, Eqs. 27-29; Section 3.5, Table 10).
    """

    def __init__(
        self,
        fusion: DualStreamOcularFusion,
        gnn: QualityGatedTemporalGNN,
        target_layer: Optional[torch.nn.Module] = None,
    ):
        self.fusion = fusion
        self.gnn = gnn
        self.target_layer = target_layer or self.fusion.convnext_stages[-1]

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate_window_saliency(
        self,
        roi_window: torch.Tensor,
        geom_window: torch.Tensor,
        m_avail: torch.Tensor,
        q_scores: torch.Tensor,
        target_class: Optional[int] = None,
        upsample_size: tuple = (224, 224),
    ) -> torch.Tensor:
        """
        Computes normalized Grad-CAM++ saliency maps S_t^(c) in [0, 1] for every frame t
        in a 64-frame window (Eqs. 27-29).
        Args:
            roi_window: (1, L, 3, 224, 224) single window tensor
            geom_window: (1, L, 8)
            m_avail: (1, L)
            q_scores: (1, L)
            target_class: Target event class index (0=FIX, 1=SAC, 2=SP). Defaults to argmax.
        Returns:
            saliency_maps: (L, H, W) tensor in [0, 1]
        """
        self.fusion.eval()
        self.gnn.eval()
        self.fusion.zero_grad()
        self.gnn.zero_grad()

        z_win, _ = self.fusion.forward_window(roi_window, geom_window, m_avail)
        logits, _, _ = self.gnn(z_win, m_avail, q_scores)

        if target_class is None:
            target_class = int(torch.argmax(logits[0]).item())

        score = logits[0, target_class]
        score.backward(retain_graph=False)

        # activations & gradients have shape (N_valid, C, h, w) where h=w=7, C=768
        A = self.activations.detach()
        dY = self.gradients.detach()

        # Eq. (27): Second- and third-order gradient pixel-wise weighting alpha_{k,ij}^{(c)}
        grad_2 = dY.pow(2)
        grad_3 = dY.pow(3)
        sum_A_grad3 = (A * grad_3).sum(dim=(2, 3), keepdim=True)
        denom = 2.0 * grad_2 + sum_A_grad3 + 1e-8
        alpha = grad_2 / denom

        # Eq. (28): Channel importance weights w_k^{(c)}
        weights = (alpha * F.relu(dY)).sum(dim=(2, 3), keepdim=True)  # (N_valid, C, 1, 1)

        # Eq. (29): ReLU-rectified weighted combination + bilinear upsampling + normalization
        cam = F.relu((weights * A).sum(dim=1, keepdim=True))  # (N_valid, 1, 7, 7)
        cam_up = F.interpolate(cam, size=upsample_size, mode="bilinear", align_corners=False)

        L = roi_window.shape[1]
        out_maps = torch.zeros((L, upsample_size[0], upsample_size[1]), device=roi_window.device)

        valid_mask = m_avail[0] > 0.5
        valid_indices = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)

        for idx_in_valid, frame_idx in enumerate(valid_indices):
            s_map = cam_up[idx_in_valid, 0]
            s_min, s_max = s_map.min(), s_map.max()
            if float((s_max - s_min).item()) > 1e-8:
                s_map = (s_map - s_min) / (s_max - s_min)
            else:
                s_map = torch.zeros_like(s_map)
            out_maps[frame_idx] = s_map

        return out_maps


def extract_region_saliency_shares(
    saliency_maps: torch.Tensor,
    seg_masks: torch.Tensor,
    m_avail: torch.Tensor,
) -> Dict[str, float]:
    """
    Aggregates normalized Grad-CAM++ saliency mass across anatomical regions
    (Pupil, Iris, Sclera, Eyelid/Periocular) over valid frames (Section 3.5, Table 10):
      - 0: Background / Eyelid-Periocular
      - 1: Sclera
      - 2: Iris
      - 3: Pupil
    """
    valid = m_avail > 0.5
    if int(valid.sum().item()) == 0:
        return {"pupil_pct": 0.0, "iris_pct": 0.0, "sclera_pct": 0.0, "eyelid_periocular_pct": 0.0}

    s_valid = saliency_maps[valid]
    m_valid = seg_masks[valid]

    total_mass = float(s_valid.sum().item()) + 1e-8
    pupil_mass = float(s_valid[m_valid == 3].sum().item())
    iris_mass = float(s_valid[m_valid == 2].sum().item())
    sclera_mass = float(s_valid[m_valid == 1].sum().item())
    eyelid_mass = float(s_valid[m_valid == 0].sum().item())

    return {
        "pupil_pct": 100.0 * pupil_mass / total_mass,
        "iris_pct": 100.0 * iris_mass / total_mass,
        "sclera_pct": 100.0 * sclera_mass / total_mass,
        "eyelid_periocular_pct": 100.0 * eyelid_mass / total_mass,
    }
