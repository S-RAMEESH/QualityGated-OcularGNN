from typing import Dict, Sequence

import numpy as np

from scripts.inference_policy import CANDIDATE_ACTIONS, CLASS_NAMES


def evaluate_adaptation_policy(
    y_true: np.ndarray,
    probs_calibrated: np.ndarray,
    q_mean: np.ndarray,
    timestamps_ms: np.ndarray,
    sequence_ids: np.ndarray,
    alpha_smooth: float = 0.60,
    tau_a: float = 0.85,
    tau_q: float = 0.80,
    persistence_k: int = 2,
    cooldown_ms: float = 1000.0,
) -> Dict[str, float]:
    """
    Evaluates the stateful causal adaptation policy across continuous participant streams
    (Section 2.7 Eqs. 30-36; Section 3.6, Table 11):
    - Coverage (% of windows eligible for adaptation)
    - False-Trigger Rate (% of active triggers whose predicted class disagrees with ground truth)
    - Precision among triggered windows (%)
    - Flicker Rate (spurious action switches per minute, switches/min)
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    probs_calibrated = np.asarray(probs_calibrated, dtype=np.float64)
    q_mean = np.asarray(q_mean, dtype=np.float64)
    timestamps_ms = np.asarray(timestamps_ms, dtype=np.float64)
    sequence_ids = np.asarray(sequence_ids)

    total_windows = len(y_true)
    eligible_count = 0
    triggered_count = 0
    false_trigger_count = 0
    total_switches = 0
    total_duration_ms = 0.0

    unique_seqs: Sequence = np.unique(sequence_ids)
    for seq_id in unique_seqs:
        mask = sequence_ids == seq_id
        seq_y = y_true[mask]
        seq_p = probs_calibrated[mask]
        seq_q = q_mean[mask]
        seq_t = timestamps_ms[mask]

        if len(seq_t) > 1:
            total_duration_ms += float(seq_t[-1] - seq_t[0])

        prev_p = None
        active_action = "Hold"
        pending_action = None
        pending_streak = 0
        last_switch_ts = -1e9

        for idx in range(len(seq_y)):
            p_cal = seq_p[idx]
            p_tilde = p_cal if prev_p is None else (alpha_smooth * p_cal + (1.0 - alpha_smooth) * prev_p)
            prev_p = p_tilde

            pred_idx = int(np.argmax(p_tilde))
            conf = float(p_tilde[pred_idx])
            pred_cls = CLASS_NAMES[pred_idx]
            gt_cls = CLASS_NAMES[int(seq_y[idx])]

            is_eligible = (conf >= tau_a) and (float(seq_q[idx]) >= tau_q)
            if not is_eligible:
                pending_action = None
                pending_streak = 0
                executed = "Hold"
            else:
                eligible_count += 1
                cand_action = CANDIDATE_ACTIONS[pred_cls]
                if cand_action == pending_action:
                    pending_streak += 1
                else:
                    pending_action = cand_action
                    pending_streak = 1

                if (
                    pending_streak >= persistence_k
                    and cand_action != active_action
                    and (float(seq_t[idx]) - last_switch_ts) >= cooldown_ms
                ):
                    active_action = cand_action
                    last_switch_ts = float(seq_t[idx])
                    total_switches += 1

                executed = active_action

            if executed != "Hold":
                triggered_count += 1
                gt_action = CANDIDATE_ACTIONS[gt_cls]
                if executed != gt_action:
                    false_trigger_count += 1

    coverage_pct = 100.0 * eligible_count / max(1, total_windows)
    false_trigger_pct = 100.0 * false_trigger_count / max(1, triggered_count)
    precision_pct = 100.0 - false_trigger_pct if triggered_count > 0 else 100.0
    total_minutes = max(total_duration_ms / 60000.0, 1e-6)
    flicker_switches_per_min = total_switches / total_minutes

    return {
        "coverage_pct": round(coverage_pct, 2),
        "false_trigger_rate_pct": round(false_trigger_pct, 2),
        "triggered_precision_pct": round(precision_pct, 2),
        "flicker_switches_per_min": round(flicker_switches_per_min, 2),
    }
