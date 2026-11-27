from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_symmetric_temporal_adjacency(window_len: int = 64, radius: int = 2) -> torch.Tensor:
    """
    Constructs fixed radius-2 temporal adjacency matrix with self-loops and
    symmetric normalization: A_tilde = D^(-1/2) A D^(-1/2) (Eqs. 22-23).
    """
    idx = torch.arange(window_len)
    adj = ((idx.unsqueeze(0) - idx.unsqueeze(1)).abs() <= radius).float()
    deg = adj.sum(dim=-1)
    deg_inv_sqrt = torch.pow(deg, -0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    adj_norm = deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
    return adj_norm


class QualityGatedGCNLayer(nn.Module):
    """
    Single quality-gated graph convolution layer (Eq. 24):
        H^(l+1) = sigma( A_tilde @ Q_t @ H^(l) @ W^(l) + b^(l) )
    """

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.20, activate: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)
        self.activate = activate

    def forward(self, h: torch.Tensor, adj_norm: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: Node representations (B, L, D_in).
            adj_norm: Symmetric normalized adjacency (L, L).
            weights: Frame quality weights w_i in [0, 1] of shape (B, L).
        """
        # Apply diagonal quality gate Q_t = diag(w_1, ..., w_L)
        h_gated = h * weights.unsqueeze(-1)
        # Graph propagation A_tilde @ (Q_t H^(l)) @ W^(l) + b^(l)
        support = self.linear(h_gated)
        out = torch.matmul(adj_norm.unsqueeze(0), support)
        if self.activate:
            out = F.relu(out)
        out = self.dropout(out)
        return out


class QualityGatedTemporalGNN(nn.Module):
    """
    Two-layer Quality-Gated Temporal GNN for ocular-event recognition (Section 3.5, Eqs. 20-26).
    - Node features: 256-D normalized ocular embedding + 1-D binary availability = 257-D
    - Architecture: 257 -> 128 -> 128 with radius-2 temporal neighborhood and dropout 0.20
    - Readout: Quality-weighted graph pooling -> 128-D window embedding e_t -> K=3 logits
    """

    def __init__(
        self,
        embed_dim: int = 256,
        hidden_dim: int = 128,
        num_classes: int = 3,
        window_len: int = 64,
        radius: int = 2,
        dropout: float = 0.20,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.window_len = window_len
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.eps = eps

        adj_norm = build_symmetric_temporal_adjacency(window_len=window_len, radius=radius)
        self.register_buffer("adj_norm", adj_norm, persistent=False)

        in_dim = embed_dim + 1  # 257-D
        self.gcn1 = QualityGatedGCNLayer(in_dim, hidden_dim, dropout=dropout, activate=True)
        self.gcn2 = QualityGatedGCNLayer(hidden_dim, hidden_dim, dropout=dropout, activate=True)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
        self,
        z_window: torch.Tensor,
        m_avail: torch.Tensor,
        q_scores: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z_window: (B, L, 256) normalized frame embeddings.
            m_avail: (B, L) binary availability indicators in {0, 1}.
            q_scores: (B, L) localization confidence scores (may contain NaN where m_avail=0).
        Returns:
            logits: (B, 3) unsmoothed window-level class logits.
            e_t: (B, 128) quality-weighted pooled graph representation.
            abstain_mask: (B,) boolean tensor True where sum(w_i) == 0.
        """
        # Clean NaNs for unavailable observations while preserving zero weight
        clean_q = torch.nan_to_num(q_scores, nan=0.0).clamp(0.0, 1.0)
        weights = clean_q * m_avail.float()  # w_i = m_i * q_i

        # Eq. (20): X_t = [Z_t || m_t^T] in R^(B x 64 x 257)
        x_node = torch.cat([z_window, m_avail.float().unsqueeze(-1)], dim=-1)

        # Eq. (24): Two-layer quality-gated GCN (257 -> 128 -> 128)
        h1 = self.gcn1(x_node, self.adj_norm, weights)
        h2 = self.gcn2(h1, self.adj_norm, weights)

        # Eq. (25): Quality-weighted graph pooling
        weight_sum = weights.sum(dim=-1, keepdim=True)  # (B, 1)
        abstain_mask = (weight_sum.squeeze(-1) <= self.eps)
        e_t = torch.sum(h2 * weights.unsqueeze(-1), dim=1) / (weight_sum + self.eps)

        # Eq. (26): Linear classifier head
        logits = self.classifier(e_t)
        return logits, e_t, abstain_mask
