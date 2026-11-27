from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import torch
import torch.nn.functional as F

from models.fusion_backbone import DualStreamOcularFusion
from models.quality_gated_gnn import QualityGatedTemporalGNN
from models.segformer_localizer import SegFormerOcularLocalizer


CLASS_NAMES = ("FIX", "SAC", "SP")
CANDIDATE_ACTIONS = {
    "FIX": "StabilizeLayout",
    "SAC": "PreloadTargets",
    "SP": "TrackGuidance",
}


@dataclass
class StreamingStepOutput:
    timestamp_ms: float
    predicted_class: Optional[str]
    confidence: float
    q_mean: float
    eligible: bool
    executed_action: str
    probs_smoothed: Optional[torch.Tensor]


class CausalOcularStreamingController:
    """
    Causal stride-1 streaming inference and confidence-gated HCI adaptation controller
    (Algorithm 2, Eqs. 30-36).
    """

    def __init__(
        self,
        localizer: SegFormerOcularLocalizer,
        fusion: DualStreamOcularFusion,
        gnn: QualityGatedTemporalGNN,
        temperature: float = 1.0,
        window_len: int = 64,
        alpha_smooth: float = 0.60,
        tau_a: float = 0.85,
        tau_q: float = 0.80,
        min_valid_frames: int = 32,
        persistence_k: int = 2,
        cooldown_ms: float = 1000.0,
        tau_blink_ms: float = 150.0,
        device: Optional[torch.device] = None,
    ):
        self.localizer = localizer.eval()
        self.fusion = fusion.eval()
        self.gnn = gnn.eval()
        self.temperature = max(float(temperature), 1e-3)
        self.window_len = window_len
        self.alpha_smooth = alpha_smooth
        self.tau_a = tau_a
        self.tau_q = tau_q
        self.min_valid_frames = min_valid_frames
        self.persistence_k = persistence_k
        self.cooldown_ms = cooldown_ms
        self.tau_blink_ms = tau_blink_ms
        self.device = device or next(gnn.parameters()).device

        self.reset()

    def reset(self) -> None:
        """Resets causal streaming buffers and stateful adaptation controller."""
        self.z_buffer: Deque[torch.Tensor] = deque(maxlen=self.window_len)
        self.m_buffer: Deque[torch.Tensor] = deque(maxlen=self.window_len)
        self.q_buffer: Deque[torch.Tensor] = deque(maxlen=self.window_len)

        self.prev_smoothed_probs: Optional[torch.Tensor] = None
        self.last_valid_bbox: Optional[torch.Tensor] = None
        self.last_valid_ts_ms: Optional[float] = None

        self.active_action: str = "Hold"
        self.pending_action: Optional[str] = None
        self.pending_streak: int = 0
        self.last_switch_ts_ms: float = -1e9

    @torch.no_grad()
    def step(
        self,
        p_loc: torch.Tensor,
        p_feat: torch.Tensor,
        timestamp_ms: float,
        is_blink_candidate: bool = False,
    ) -> StreamingStepOutput:
        """
        Processes a single causal incoming frame I_t at timestamp_ms (Algorithm 2).
        Args:
            p_loc: (1, 3, 224, 224) normalized localization input.
            p_feat: (1, 3, 224, 224) normalized feature input.
            timestamp_ms: Current frame timestamp in milliseconds.
            is_blink_candidate: Whether short-interval eyelid closure is detected.
        """
        p_loc = p_loc.to(self.device)
        p_feat = p_feat.to(self.device)

        blink_elapsed = (
            float(timestamp_ms - self.last_valid_ts_ms)
            if (is_blink_candidate and self.last_valid_ts_ms is not None)
            else 0.0
        )

        loc_out = self.localizer.extract_roi_and_geometry(
            p_loc=p_loc,
            p_feat=p_feat,
            last_valid_bbox=self.last_valid_bbox,
            is_blink_candidate=torch.tensor([is_blink_candidate], device=self.device),
            blink_elapsed_ms=torch.tensor([blink_elapsed], device=self.device),
            tau_blink_ms=self.tau_blink_ms,
        )

        m_t = loc_out["m_avail"][0]
        q_t = loc_out["q_scores"][0]
        roi_t = loc_out["roi_crops"]
        geom_t = loc_out["geom_desc"]

        if float(m_t.item()) > 0.5:
            if not torch.isnan(q_t) and float(q_t.item()) >= self.tau_q:
                self.last_valid_bbox = loc_out["bboxes"].clone()
                self.last_valid_ts_ms = float(timestamp_ms)
            z_t, _ = self.fusion.forward_frame(roi_t, geom_t)
            z_vec = z_t[0]
        else:
            z_vec = torch.zeros(self.fusion.embed_dim, device=self.device)

        self.z_buffer.append(z_vec)
        self.m_buffer.append(m_t)
        self.q_buffer.append(q_t)

        # Wait until full L=64 causal window buffer is populated
        if len(self.z_buffer) < self.window_len:
            return StreamingStepOutput(
                timestamp_ms=timestamp_ms,
                predicted_class=None,
                confidence=0.0,
                q_mean=0.0,
                eligible=False,
                executed_action="Hold",
                probs_smoothed=None,
            )

        z_win = torch.stack(list(self.z_buffer), dim=0).unsqueeze(0)  # (1, 64, 256)
        m_win = torch.stack(list(self.m_buffer), dim=0).unsqueeze(0)  # (1, 64)
        q_win = torch.stack(list(self.q_buffer), dim=0).unsqueeze(0)  # (1, 64)

        logits, _, abstain_mask = self.gnn(z_win, m_win, q_win)
        valid_count = int(m_win.sum().item())

        if bool(abstain_mask[0].item()) or valid_count < self.min_valid_frames:
            return StreamingStepOutput(
                timestamp_ms=timestamp_ms,
                predicted_class=None,
                confidence=0.0,
                q_mean=0.0,
                eligible=False,
                executed_action="Hold",
                probs_smoothed=self.prev_smoothed_probs,
            )

        # Eq. (30) & Algorithm 2 Line 13: Temperature-calibrated softmax + exponential smoothing
        probs_cal = F.softmax(logits[0] / self.temperature, dim=-1)
        if self.prev_smoothed_probs is None:
            probs_tilde = probs_cal
        else:
            probs_tilde = (
                self.alpha_smooth * probs_cal
                + (1.0 - self.alpha_smooth) * self.prev_smoothed_probs
            )
        self.prev_smoothed_probs = probs_tilde

        conf_val, pred_idx = torch.max(probs_tilde, dim=-1)
        conf = float(conf_val.item())
        pred_cls = CLASS_NAMES[int(pred_idx.item())]

        # Eq. (33): Window mean localization quality over valid frames
        valid_q = q_win[0][m_win[0] > 0.5]
        valid_q = torch.nan_to_num(valid_q, nan=0.0)
        q_mean = float(valid_q.mean().item()) if valid_q.numel() > 0 else 0.0

        # Eq. (32): Dual-threshold eligibility gate (conf >= tau_a and q_mean >= tau_q)
        eligible = (conf >= self.tau_a) and (q_mean >= self.tau_q)

        # Eqs. (34)-(36): Persistence-filtered and cooldown-constrained action selection
        if not eligible:
            self.pending_action = None
            self.pending_streak = 0
            executed = "Hold"
        else:
            cand_action = CANDIDATE_ACTIONS[pred_cls]
            if cand_action == self.pending_action:
                self.pending_streak += 1
            else:
                self.pending_action = cand_action
                self.pending_streak = 1

            if (
                self.pending_streak >= self.persistence_k
                and cand_action != self.active_action
                and (timestamp_ms - self.last_switch_ts_ms) >= self.cooldown_ms
            ):
                self.active_action = cand_action
                self.last_switch_ts_ms = float(timestamp_ms)

            executed = self.active_action

        return StreamingStepOutput(
            timestamp_ms=timestamp_ms,
            predicted_class=pred_cls,
            confidence=conf,
            q_mean=q_mean,
            eligible=eligible,
            executed_action=executed,
            probs_smoothed=probs_tilde.detach().cpu(),
        )
