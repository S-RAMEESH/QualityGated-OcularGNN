import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OcularEventArcFaceLoss(nn.Module):
    """
    Training-only ArcFace angular-margin auxiliary objective (Eqs. 27-29).
    Operates on the L2-normalized window-level graph embedding e_t over K=3
    operational eye-movement classes (Fixation, Saccade, Smooth Pursuit),
    NOT biometric participant identities.
    """

    def __init__(
        self,
        in_features: int = 128,
        num_classes: int = 3,
        scale: float = 30.0,
        margin: float = 0.30,
        lambda_arc: float = 0.20,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.lambda_arc = lambda_arc
        self.eps = eps

        self.prototypes = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.prototypes)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(
        self,
        logits: torch.Tensor,
        e_t: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            logits: (B, K) softmax classifier logits from Eq. (26).
            e_t: (B, 128) pooled graph embedding from Eq. (25).
            targets: (B,) verified window-level ocular-event class indices in {0, 1, 2}.
        Returns:
            total_loss, ce_loss, arc_loss
        """
        ce_loss = F.cross_entropy(logits, targets.long())

        # L2-normalize pooled graph representation g_n and class prototypes w_c
        g_norm = F.normalize(e_t, p=2, dim=-1, eps=self.eps)
        w_norm = F.normalize(self.prototypes, p=2, dim=-1, eps=self.eps)

        # cos(theta_{n,c}) = w_c^T g_n
        cosine = F.linear(g_norm, w_norm).clamp(-1.0 + self.eps, 1.0 - self.eps)
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=self.eps))

        # cos(theta + m_a)
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(targets.long(), num_classes=self.prototypes.size(0)).float()
        arc_logits = self.scale * (one_hot * phi + (1.0 - one_hot) * cosine)
        arc_loss = F.cross_entropy(arc_logits, targets.long())

        total_loss = ce_loss + self.lambda_arc * arc_loss
        return total_loss, ce_loss, arc_loss
