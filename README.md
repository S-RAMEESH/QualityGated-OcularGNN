# QualityGated-OcularGNN

Official PyTorch reference implementation for **"Interpretable Quality-Gated Graph Neural Networks for Ocular-Event Recognition in Adaptive Human–Computer Interaction."**

## Architecture Overview

The framework implements a two-stage, quality-aware pipeline for real-time eye-movement recognition (Fixation `FIX`, Saccade `SAC`, Smooth Pursuit `SP`) and confidence-gated human–computer interaction (HCI) adaptation:

1. **Stage 1 — Anatomical Ocular Localization (`models/segformer_localizer.py`)**
   * Semantic segmentation with **SegFormer-B0** (`nvidia/mit-b0`) predicting four pixel classes (background/eyelid, sclera, iris, pupil) trained on native OpenEDS masks with composite cross-entropy and multi-class Dice loss ($0.5\,\mathcal{L}_{\text{CE}} + 0.5\,\mathcal{L}_{\text{Dice}}$).
   * Quality-gated Region-of-Interest (ROI) cropping with margin expansion ($\delta = 0.25$), blink-continuity bounding-box fallback ($\tau_{\text{blink}} = 150\text{ ms}$), scalar localization confidence $q_t \in [0, 1]$, and an 8-dimensional geometric descriptor $\mathbf{g}_t$.
2. **Stage 2 — Dual-Stream Appearance–Geometry Fusion (`models/fusion_backbone.py`)**
   * Extracts local texture representations via **ConvNeXt-Tiny** ($768$-D) and global spatial context via **Swin-Tiny** ($768$-D), concatenated with the geometric descriptor $\mathbf{g}_t$ ($8$-D) and projected to a $256$-D frame embedding $\mathbf{z}_t$.
3. **Stage 3 — Quality-Gated Temporal Graph Reasoning (`models/quality_gated_gnn.py`)**
   * Constructs a 64-frame temporal graph ($L = 64$, bidirectional local edges within radius $r = 2$ plus self-loops) modulated by frame availability masks $m_t \in \{0, 1\}$ and localization quality scores $q_t$.
   * Applies two layers of quality-gated message passing with temperature-scaled edge attention ($\tau = 0.25$), quality-weighted attention readout, and hybrid classification supervision ($\mathcal{L}_{\text{CE}} + 0.20\,\mathcal{L}_{\text{ArcFace}}$ with $s = 30.0, m = 0.30$ in `models/arcface_loss.py`).
4. **Stage 4 — Causal Streaming & Safety-Gated HCI Adaptation (`scripts/inference_policy.py`)**
   * Post-hoc validation temperature scaling ($T^*$), exponential probability smoothing ($\alpha = 0.60$), dual-threshold eligibility gating ($\hat{p}_{\max} \ge 0.85$ and $\bar{q} \ge 0.80$), persistence filtering ($K = 2$), and switching cooldown ($\Delta t_{\text{cool}} = 1000\text{ ms}$).

## Repository Structure

```text
QualityGated-OcularGNN/
├── models/
│   ├── __init__.py
│   ├── segformer_localizer.py   # Stage-1 SegFormer-B0 localizer, q_t scoring, and 8-D geometry
│   ├── fusion_backbone.py       # Dual-stream ConvNeXt-Tiny + Swin-Tiny + geometric fusion
│   ├── quality_gated_gnn.py     # Quality-gated temporal GNN and quality-weighted pooling
│   └── arcface_loss.py          # Hybrid Cross-Entropy + additive angular margin (ArcFace) loss
├── scripts/
│   ├── __init__.py
│   ├── train.py                 # Deterministic two-stage training & L-BFGS temperature scaling
│   ├── inference_policy.py      # Causal stride-1 streaming controller & adaptation policy
│   └── benchmark_latency.py     # End-to-end B=1 FP32 latency and peak GPU memory profiler
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py               # OpenEDS mIoU/Dice, TEyeD Macro-F1/MCC/AUC, and 15-bin ECE/Brier/NLL
│   ├── gradcam_pp.py            # Grad-CAM++ attribution & anatomical region saliency shares
│   └── policy_audit.py          # Streaming coverage, false-trigger rate, and flicker rate audit
├── requirements.txt
├── LICENSE
└── README.md
