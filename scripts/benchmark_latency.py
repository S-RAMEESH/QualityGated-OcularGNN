import time
from typing import Dict

import numpy as np
import torch

from models.fusion_backbone import DualStreamOcularFusion
from models.quality_gated_gnn import QualityGatedTemporalGNN
from models.segformer_localizer import SegFormerOcularLocalizer
from scripts.inference_policy import CausalOcularStreamingController


@torch.no_grad()
def benchmark_streaming_updates(
    device_str: str = "cuda",
    warmup_updates: int = 100,
    timed_updates: int = 1000,
    frame_interval_ms: float = 10.0,
) -> Dict[str, float]:
    """
    Reproduces end-to-end streaming latency and GPU memory profiling (Section 3.7, Table 13):
    - Batch size B = 1, FP32 precision
    - Stride-1 cached frame embedding reuse
    - 100 warm-up updates followed by 1,000 timed updates with CUDA synchronization
    """
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    localizer = SegFormerOcularLocalizer(pretrained_encoder="nvidia/mit-b0", num_classes=4).to(device).eval()
    fusion = DualStreamOcularFusion(pretrained=False, geom_dim=8, embed_dim=256).to(device).eval()
    gnn = QualityGatedTemporalGNN(embed_dim=256, hidden_dim=128, num_classes=3, window_len=64).to(device).eval()

    controller = CausalOcularStreamingController(
        localizer=localizer,
        fusion=fusion,
        gnn=gnn,
        temperature=1.0,
        device=device,
    )

    benchmark_frame = torch.rand((1, 3, 224, 224), device=device, dtype=torch.float32)

    # Pre-populate the 64-frame causal buffer
    ts = 0.0
    for _ in range(64):
        controller.step(benchmark_frame, benchmark_frame, timestamp_ms=ts)
        ts += frame_interval_ms

    # 100 warm-up updates
    for _ in range(warmup_updates):
        controller.step(benchmark_frame, benchmark_frame, timestamp_ms=ts)
        ts += frame_interval_ms

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    latencies_ms = []
    for _ in range(timed_updates):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        controller.step(benchmark_frame, benchmark_frame, timestamp_ms=ts)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        latencies_ms.append((t1 - t0) * 1000.0)
        ts += frame_interval_ms

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(lat_arr.mean())
    p95_ms = float(np.percentile(lat_arr, 95))
    throughput_hz = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    return {
        "mean_latency_ms": round(mean_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "throughput_hz": round(throughput_hz, 1),
        "peak_gpu_memory_mb": round(peak_mem_mb, 1),
    }


if __name__ == "__main__":
    results = benchmark_streaming_updates()
    print("End-to-End Causal Streaming Benchmark (B=1, FP32):", results)
