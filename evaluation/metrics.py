from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_segmentation_metrics(
    pred_masks: torch.Tensor,
    gt_masks: torch.Tensor,
    num_classes: int = 4,
) -> Dict[str, float]:
    """
    Computes Stage-1 ocular segmentation metrics on OpenEDS (Eqs. 5-7, Table 4):
    - Class-wise IoU and Dice for Sclera (1), Iris (2), Pupil (3)
    - Ocular mIoU and Mean Dice across foreground ocular structures (c in {1, 2, 3})
    """
    pred = pred_masks.view(-1)
    gt = gt_masks.view(-1)

    class_names = {1: "sclera", 2: "iris", 3: "pupil"}
    ious: List[float] = []
    dices: List[float] = []
    results: Dict[str, float] = {}

    for c in range(1, num_classes):
        p_c = pred == c
        g_c = gt == c
        inter = float((p_c & g_c).sum().item())
        union = float((p_c | g_c).sum().item())
        denom_dice = float(p_c.sum().item() + g_c.sum().item())

        iou = inter / (union + 1e-8)
        dice = (2.0 * inter) / (denom_dice + 1e-8)

        name = class_names.get(c, f"class_{c}")
        results[f"{name}_iou"] = iou
        results[f"{name}_dice"] = dice
        ious.append(iou)
        dices.append(dice)

    results["ocular_miou"] = float(np.mean(ious))
    results["mean_dice"] = float(np.mean(dices))
    return results


def compute_classification_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: tuple = ("FIX", "SAC", "SP"),
) -> Dict[str, float]:
    """
    Computes Stage-2 ocular event classification metrics on TEyeD (Section 3.3, Tables 5-7):
    - Accuracy, Balanced Accuracy, Macro-F1, Weighted-F1, MCC, Macro-AUC, and per-class P/R/F1.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_probs = np.asarray(y_probs, dtype=np.float64)
    y_pred = np.argmax(y_probs, axis=-1)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))

    try:
        macro_auc = float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro"))
    except ValueError:
        macro_auc = float("nan")

    prec, rec, f1_cls, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )

    metrics: Dict[str, float] = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mcc": mcc,
        "macro_auc": macro_auc,
    }

    for idx, cls_name in enumerate(class_names):
        metrics[f"{cls_name}_precision"] = float(prec[idx])
        metrics[f"{cls_name}_recall"] = float(rec[idx])
        metrics[f"{cls_name}_f1"] = float(f1_cls[idx])

    return metrics


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, float]:
    """
    Computes probabilistic reliability metrics (Section 3.6, Table 12):
    - 15-bin Expected Calibration Error (ECE)
    - Multi-class Brier Score
    - Negative Log-Likelihood (NLL)
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_probs = np.clip(np.asarray(y_probs, dtype=np.float64), 1e-12, 1.0)
    num_samples, num_classes = y_probs.shape

    confidences = np.max(y_probs, axis=-1)
    predictions = np.argmax(y_probs, axis=-1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_idx in range(n_bins):
        low, high = bin_boundaries[b_idx], bin_boundaries[b_idx + 1]
        if b_idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        prop_in_bin = float(np.mean(in_bin))
        if prop_in_bin > 0.0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            conf_in_bin = float(np.mean(confidences[in_bin]))
            ece += abs(acc_in_bin - conf_in_bin) * prop_in_bin

    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((y_probs - one_hot) ** 2, axis=-1)))
    nll = float(-np.mean(np.log(y_probs[np.arange(num_samples), y_true])))

    return {
        "ece": float(ece),
        "brier_score": brier,
        "nll": nll,
    }
