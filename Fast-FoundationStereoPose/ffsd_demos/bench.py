"""
FFS Stereo Inference Benchmark
Measures wall-clock time (CPU, no CUDA/MPS) for the main pipeline stages.
"""

import os, sys, time
import torch
import yaml

FFS_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.append(FFS_DIR)
from core.utils.utils import InputPadder

torch.autograd.set_grad_enabled(False)

# ── Model loading ────────────────────────────────────────────────────────────
MODEL_DIR  = os.path.join(FFS_DIR, "weights/23-36-37/model_best_bp2_serialize.pth")
CFG_FILE   = os.path.join(FFS_DIR, "weights/23-36-37/cfg.yaml")
MAX_DISP   = 192
BASE_ITERS = 8

print("Loading FFS model …")
with open(CFG_FILE, 'r') as f:
    cfg = yaml.safe_load(f)
cfg['valid_iters'] = BASE_ITERS
cfg['max_disp']    = MAX_DISP

model = torch.load(MODEL_DIR, map_location='cpu', weights_only=False)
model.args.valid_iters = BASE_ITERS
model.args.max_disp    = MAX_DISP
model.cpu().eval()
print("Model loaded.\n")


# ── Helpers ──────────────────────────────────────────────────────────────────
def make_input(H=480, W=640):
    img = torch.randn(1, 3, H, W).float()
    padder = InputPadder(img.shape, divis_by=32, force_square=False)
    p, _ = padder.pad(img, img)
    return p

def timeit(fn, runs=3):
    """Return mean elapsed time in milliseconds over `runs` calls."""
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return sum(times) / len(times), times

def sep(title=""):
    w = 60
    if title:
        print(f"\n{'─'*4} {title} {'─'*(w-6-len(title))}")
    else:
        print("─" * w)


# ── Warmup ───────────────────────────────────────────────────────────────────
print("Warming up …")
dummy = make_input(480, 640)
_ = model.forward(dummy, dummy, iters=BASE_ITERS, test_mode=True,
                  optimize_build_volume='pytorch1')
print("Warmup done.\n")


# ── 1. Feature extractor only ────────────────────────────────────────────────
sep("Feature extractor  (1×3×480×640 → concat 2×3×480×640)")
img = make_input(480, 640)
img_pair = torch.cat([img, img], dim=0)   # mimics how forward() calls it

# warmup
_ = model.feature(img_pair)

feat_mean_step1, runs = timeit(lambda: model.feature(img_pair), runs=3)
print(f"  Run times : {[f'{t:.1f}' for t in runs]} ms")
print(f"  Mean      : {feat_mean_step1:.1f} ms")


# ── 2. Full forward (baseline: VALID_ITERS=8, 480×640) ──────────────────────
sep("Full forward — VALID_ITERS=8, 480×640")
img = make_input(480, 640)
model.args.valid_iters = 8

_ = model.forward(img, img, iters=8, test_mode=True,
                  optimize_build_volume='pytorch1')   # 2nd warmup

mean_ms, runs = timeit(
    lambda: model.forward(img, img, iters=8, test_mode=True,
                          optimize_build_volume='pytorch1'),
    runs=3
)
print(f"  Run times : {[f'{t:.1f}' for t in runs]} ms")
print(f"  Mean      : {mean_ms:.1f} ms")


# ── 3. Sweep VALID_ITERS at full resolution ─────────────────────────────────
sep("Sweep VALID_ITERS — 480×640")
img = make_input(480, 640)
results_full = {}
for iters in [1, 2, 4, 8]:
    model.args.valid_iters = iters
    # one extra warmup per config
    _ = model.forward(img, img, iters=iters, test_mode=True,
                      optimize_build_volume='pytorch1')
    mean_ms, runs = timeit(
        lambda it=iters: model.forward(img, img, iters=it, test_mode=True,
                                       optimize_build_volume='pytorch1'),
        runs=3
    )
    results_full[iters] = mean_ms
    print(f"  iters={iters:2d}  runs={[f'{t:.1f}' for t in runs]} ms  mean={mean_ms:.1f} ms")


# ── 4. Half resolution (240×320) for VALID_ITERS = 4, 8 ─────────────────────
sep("Half resolution 240×320 — VALID_ITERS 4 & 8")
img_half = make_input(240, 320)
results_half = {}
for iters in [4, 8]:
    model.args.valid_iters = iters
    _ = model.forward(img_half, img_half, iters=iters, test_mode=True,
                      optimize_build_volume='pytorch1')
    mean_ms, runs = timeit(
        lambda it=iters: model.forward(img_half, img_half, iters=it,
                                       test_mode=True,
                                       optimize_build_volume='pytorch1'),
        runs=3
    )
    results_half[iters] = mean_ms
    print(f"  iters={iters:2d}  runs={[f'{t:.1f}' for t in runs]} ms  mean={mean_ms:.1f} ms")


# ── Summary table ────────────────────────────────────────────────────────────
sep("SUMMARY")
print(f"  {'Stage':<50}  {'Mean (ms)':>10}")
print(f"  {'-'*50}  {'-'*10}")
print(f"  {'Feature extractor only  (480×640, batch=2)':<50}  {feat_mean_step1:>10.1f}")
print()
print(f"  Full forward 480×640:")
for it, ms in results_full.items():
    print(f"    iters={it:2d}  →  {ms:8.1f} ms")
print()
print(f"  Full forward 240×320 (half res):")
for it, ms in results_half.items():
    print(f"    iters={it:2d}  →  {ms:8.1f} ms")
print()
print(f"  Half-res speedup vs full-res (same iters):")
for it in [4, 8]:
    if it in results_full and it in results_half:
        speedup = results_full[it] / results_half[it]
        print(f"    iters={it:2d}  {results_full[it]:.1f} ms → {results_half[it]:.1f} ms  ({speedup:.2f}×)")
sep()
print("Done.")
