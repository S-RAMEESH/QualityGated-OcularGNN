import math
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from models.arcface_loss import OcularEventArcFaceLoss
from models.fusion_backbone import DualStreamOcularFusion
from models.quality_gated_gnn import QualityGatedTemporalGNN
from models.segformer_localizer import SegFormerOcularLocalizer, SegmentationLoss


DEFAULT_SEEDS = [42, 123, 456, 789, 1024]


def set_seed(seed: int) -> None:
    """Enforces deterministic execution across fixed experimental seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TemperatureScaler(nn.Module):
    """
    Post-hoc validation-fitted temperature scaling (Algorithm 1, Line 16; Table 12):
        p_calibrated = softmax(logits / T*),  T* > 0
    """

    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temp).clamp(min=1e-3, max=100.0)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 200) -> float:
        """Optimizes scalar T* on validation logits via NLL minimization (L-BFGS)."""
        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.05, max_iter=max_iter)

        def _closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(val_logits), val_labels.long())
            loss.backward()
            return loss

        optimizer.step(_closure)
        return float(self.temperature.item())


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warm-up followed by cosine decay schedule (Table 3)."""

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_stage1_segformer(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    seed: int = 42,
    epochs: int = 40,
    lr: float = 6e-5,
    weight_decay: float = 1e-2,
    save_path: str = "checkpoints/segformer_b0_best.pt",
) -> SegFormerOcularLocalizer:
    """
    Stage 1 (Algorithm 1, Line 2; Table 3):
    Train SegFormer-B0 on native OpenEDS pixel masks using 0.5 L_CE + 0.5 L_Dice.
    """
    set_seed(seed)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    model = SegFormerOcularLocalizer(pretrained_encoder="nvidia/mit-b0", num_classes=4).to(device)
    criterion = SegmentationLoss(num_classes=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_miou = -1.0

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            p_loc = batch["p_loc"].to(device)
            masks = batch["mask"].to(device)

            optimizer.zero_grad()
            logits = model.forward_logits(p_loc)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Validation ocular mIoU (classes 1=sclera, 2=iris, 3=pupil)
        model.eval()
        inter = torch.zeros(3, device=device)
        union = torch.zeros(3, device=device)
        with torch.no_grad():
            for batch in val_loader:
                p_loc = batch["p_loc"].to(device)
                masks = batch["mask"].to(device)
                preds = torch.argmax(model.forward_logits(p_loc), dim=1)
                for c_idx, cls_id in enumerate([1, 2, 3]):
                    p_c = preds == cls_id
                    g_c = masks == cls_id
                    inter[c_idx] += (p_c & g_c).sum()
                    union[c_idx] += (p_c | g_c).sum()

        val_miou = float((inter / (union + 1e-6)).mean().item())
        if val_miou > best_val_miou:
            best_val_miou = val_miou
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device))
    return model


def train_stage2_temporal_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    seed: int = 42,
    max_epochs: int = 50,
    warmup_epochs: int = 5,
    patience: int = 10,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    grad_clip_norm: float = 1.0,
    save_path: str = "checkpoints/temporal_gnn_seed42.pt",
) -> Tuple[DualStreamOcularFusion, QualityGatedTemporalGNN, TemperatureScaler]:
    """
    Stage 2 (Algorithm 1, Lines 4-16; Table 3):
    Joint fine-tuning of ConvNeXt-Tiny, Swin-Tiny, projection layer, and Quality-Gated GNN
    on participant-disjoint TEyeD 64-frame windows (stride 16), followed by validation temperature scaling.
    """
    set_seed(seed)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fusion = DualStreamOcularFusion(pretrained=True, geom_dim=8, embed_dim=256).to(device)
    gnn = QualityGatedTemporalGNN(embed_dim=256, hidden_dim=128, num_classes=3, window_len=64, radius=2, dropout=0.20).to(device)
    criterion = OcularEventArcFaceLoss(in_features=128, num_classes=3, scale=30.0, margin=0.30, lambda_arc=0.20).to(device)

    params = list(fusion.parameters()) + list(gnn.parameters()) + list(criterion.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = build_cosine_warmup_scheduler(optimizer, warmup_epochs=warmup_epochs, total_epochs=max_epochs)

    best_val_macro_f1 = -1.0
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        fusion.train()
        gnn.train()
        criterion.train()

        for batch in train_loader:
            roi_win = batch["roi_window"].to(device)     # (B, 64, 3, 224, 224)
            geom_win = batch["geom_window"].to(device)   # (B, 64, 8)
            m_avail = batch["m_avail"].to(device)        # (B, 64)
            q_scores = batch["q_scores"].to(device)      # (B, 64)
            labels = batch["label"].to(device)           # (B,)

            z_win, _ = fusion.forward_window(roi_win, geom_win, m_avail)
            logits, e_t, abstain_mask = gnn(z_win, m_avail, q_scores)

            # Algorithm 1, Line 11: Exclude zero-quality windows from optimization
            valid = ~abstain_mask
            if valid.sum().item() == 0:
                continue

            optimizer.zero_grad()
            loss, _, _ = criterion(logits[valid], e_t[valid], labels[valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip_norm)
            optimizer.step()

        scheduler.step()

        # Validation evaluation (Macro-F1)
        val_logits, val_labels = collect_logits(fusion, gnn, val_loader, device)
        val_preds = torch.argmax(val_logits, dim=-1).cpu().numpy()
        val_macro_f1 = float(f1_score(val_labels.cpu().numpy(), val_preds, average="macro", zero_division=0))

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            epochs_no_improve = 0
            torch.save(
                {"fusion": fusion.state_dict(), "gnn": gnn.state_dict(), "seed": seed, "val_macro_f1": val_macro_f1},
                save_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    # Load optimal checkpoint & fit temperature parameter T* on validation logits (Algorithm 1, Line 16)
    ckpt = torch.load(save_path, map_location=device)
    fusion.load_state_dict(ckpt["fusion"])
    gnn.load_state_dict(ckpt["gnn"])

    val_logits, val_labels = collect_logits(fusion, gnn, val_loader, device)
    temp_scaler = TemperatureScaler(init_temp=1.0).to(device)
    t_star = temp_scaler.fit(val_logits, val_labels)
    ckpt["temperature"] = t_star
    torch.save(ckpt, save_path)

    return fusion, gnn, temp_scaler


@torch.no_grad()
def collect_logits(
    fusion: DualStreamOcularFusion,
    gnn: QualityGatedTemporalGNN,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    fusion.eval()
    gnn.eval()
    all_logits: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    for batch in loader:
        roi_win = batch["roi_window"].to(device)
        geom_win = batch["geom_window"].to(device)
        m_avail = batch["m_avail"].to(device)
        q_scores = batch["q_scores"].to(device)
        labels = batch["label"].to(device)

        z_win, _ = fusion.forward_window(roi_win, geom_win, m_avail)
        logits, _, abstain_mask = gnn(z_win, m_avail, q_scores)
        valid = ~abstain_mask
        if valid.sum().item() > 0:
            all_logits.append(logits[valid])
            all_labels.append(labels[valid])

    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)
