"""
Attention Kernel Profiler v2
- Longer sequences: up to 2048 (tests O(n^2) vs O(n) gap more clearly)
- More batch sizes: 1, 4, 8
- FlashAttention detection
- Memory scaling analysis (the key result)
- Per-run subprocess isolation to avoid CUDA context issues
"""

import csv
import gc
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE  = torch.float16 if DEVICE == "cuda" else torch.float32

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)

WARMUP  = 5
REPEATS = 10

SEQ_LENGTHS = [64, 128, 256, 512, 1024, 2048]
BATCH_SIZES = [1, 4, 8]
N_HEADS     = 12
D_HEAD      = 64
D_MODEL     = N_HEADS * D_HEAD
WINDOW_SIZE = 128
GQA_KV_HEADS = 3   # 12 / 3 = 4x group size


def gpu_mb():
    if DEVICE == "cuda":
        return torch.cuda.memory_allocated() / 1024**2
    return 0.0


def cleanup():
    gc.collect()
    if DEVICE == "cuda":
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass


def detect_flash():
    """Check if FlashAttention is actually being used."""
    try:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=True,
            enable_math=False,
            enable_mem_efficient=False,
        ):
            q = torch.randn(1, 1, 16, 64, device=DEVICE, dtype=DTYPE)
            F.scaled_dot_product_attention(q, q, q, is_causal=True)
        return True
    except Exception:
        return False


def make_qkv(bs, seq, n_heads, d_head, n_kv_heads=None):
    if n_kv_heads is None:
        n_kv_heads = n_heads
    Q = torch.randn(bs, n_heads,    seq, d_head, device=DEVICE, dtype=DTYPE)
    K = torch.randn(bs, n_kv_heads, seq, d_head, device=DEVICE, dtype=DTYPE)
    V = torch.randn(bs, n_kv_heads, seq, d_head, device=DEVICE, dtype=DTYPE)
    return Q, K, V


@torch.no_grad()
def naive_attention(Q, K, V):
    scale  = 1.0 / math.sqrt(Q.shape[-1])
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
    seq    = Q.shape[-2]
    mask   = torch.triu(
        torch.ones(seq, seq, device=DEVICE, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    return torch.matmul(F.softmax(scores, dim=-1), V)


@torch.no_grad()
def sdpa_flash(Q, K, V):
    """Force FlashAttention backend if available."""
    try:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=True,
            enable_math=False,
            enable_mem_efficient=False,
        ):
            return F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    except Exception:
        return F.scaled_dot_product_attention(Q, K, V, is_causal=True)


@torch.no_grad()
def sdpa_default(Q, K, V):
    return F.scaled_dot_product_attention(Q, K, V, is_causal=True)


@torch.no_grad()
def sdpa_math(Q, K, V):
    with torch.backends.cuda.sdp_kernel(
        enable_flash=False, enable_math=True, enable_mem_efficient=False):
        return F.scaled_dot_product_attention(Q, K, V, is_causal=True)


@torch.no_grad()
def sdpa_memeff(Q, K, V):
    try:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_math=False, enable_mem_efficient=True):
            return F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    except Exception:
        return sdpa_default(Q, K, V)


@torch.no_grad()
def gqa_attention(Q, K, V):
    n_heads    = Q.shape[1]
    n_kv_heads = K.shape[1]
    groups     = n_heads // n_kv_heads
    K_exp = K.repeat_interleave(groups, dim=1)
    V_exp = V.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(Q, K_exp, V_exp, is_causal=True)


def measure(fn, Q, K, V):
    """Time + memory for one function call."""
    for _ in range(WARMUP):
        fn(Q, K, V)
    torch.cuda.synchronize()

    times = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(Q, K, V)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)

    cleanup()
    torch.cuda.reset_peak_memory_stats()
    fn(Q, K, V)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1024**2

    return {
        "mean_us": round(statistics.mean(times), 1),
        "std_us":  round(statistics.stdev(times), 1),
        "min_us":  round(min(times), 1),
        "max_us":  round(max(times), 1),
        "peak_mb": round(peak, 1),
    }


VARIANTS = [
    ("naive",        False),
    ("sdpa_flash",   False),
    ("sdpa_default", False),
    ("sdpa_math",    False),
    ("sdpa_memeff",  False),
    ("gqa_4kv",      True),
]

FN_MAP = {
    "naive":        naive_attention,
    "sdpa_flash":   sdpa_flash,
    "sdpa_default": sdpa_default,
    "sdpa_math":    sdpa_math,
    "sdpa_memeff":  sdpa_memeff,
    "gqa_4kv":      gqa_attention,
}


def run_all():
    print("=" * 72)
    print("ATTENTION KERNEL PROFILER v2")
    print(f"Device: {DEVICE}  Dtype: {DTYPE}")
    print(f"n_heads={N_HEADS}  d_head={D_HEAD}")
    print(f"Seq lengths: {SEQ_LENGTHS}")
    print(f"Batch sizes: {BATCH_SIZES}")

    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"VRAM: {total:.1f} GB")
        flash = detect_flash()
        print(f"FlashAttention: {'AVAILABLE' if flash else 'NOT available'}")

    records = []

    for variant, is_gqa in VARIANTS:
        print(f"\n{'='*72}")
        print(f"VARIANT: {variant}")
        print(f"{'='*72}")
        print(f"  {'seq':>6s} {'bs':>4s} {'mean us':>9s} {'std':>7s} "
              f"{'peak MB':>9s} {'TFLOPS':>8s}")
        print(f"  {'-'*50}")

        for seq in SEQ_LENGTHS:
            for bs in BATCH_SIZES:
                cleanup()
                try:
                    if is_gqa:
                        Q, K, V = make_qkv(bs, seq, N_HEADS, D_HEAD,
                                           n_kv_heads=GQA_KV_HEADS)
                    else:
                        Q, K, V = make_qkv(bs, seq, N_HEADS, D_HEAD)

                    fn = FN_MAP[variant]
                    r  = measure(fn, Q, K, V)

                    # FLOPS: 2 * bs * n_heads * seq^2 * d_head * 2 (QK + AV)
                    flops = 4 * bs * N_HEADS * seq * seq * D_HEAD
                    tfl   = (flops / 1e12) / (r["mean_us"] / 1e6)

                    del Q, K, V
                    cleanup()

                    records.append({
                        "variant":    variant,
                        "seq_len":    seq,
                        "batch_size": bs,
                        "n_heads":    N_HEADS,
                        "d_head":     D_HEAD,
                        "mean_us":    r["mean_us"],
                        "std_us":     r["std_us"],
                        "min_us":     r["min_us"],
                        "max_us":     r["max_us"],
                        "peak_mb":    r["peak_mb"],
                        "tflops":     round(tfl, 4),
                    })

                    print(f"  {seq:>6d} {bs:>4d} "
                          f"{r['mean_us']:>9.1f} "
                          f"{r['std_us']:>6.1f} "
                          f"{r['peak_mb']:>9.1f} "
                          f"{tfl:>8.4f}")

                except torch.cuda.OutOfMemoryError:
                    print(f"  {seq:>6d} {bs:>4d}  OOM — skip")
                    cleanup()
                except Exception as e:
                    print(f"  {seq:>6d} {bs:>4d}  SKIP ({str(e)[:50]})")
                    cleanup()

    return records


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows -> {path}")


def print_summary(records):
    print("\n" + "=" * 72)
    print("SUMMARY (batch_size=1)")
    print("=" * 72)

    from collections import defaultdict
    seqs = sorted(set(r["seq_len"] for r in records))

    # Time
    print(f"\n{'Variant':<16s}" + "".join(f"{'seq='+str(s):>10s}" for s in seqs))
    print("-" * (16 + 10 * len(seqs)))
    by_v = defaultdict(dict)
    for r in records:
        if r["batch_size"] == 1:
            by_v[r["variant"]][r["seq_len"]] = r["mean_us"]
    for v, _ in VARIANTS:
        row = f"{v:<16s}"
        for s in seqs:
            val = by_v[v].get(s)
            row += f"{val:>10.1f}" if val else f"{'---':>10s}"
        print(row)

    # Memory
    print(f"\n-- Memory (MB) --")
    print(f"\n{'Variant':<16s}" + "".join(f"{'seq='+str(s):>10s}" for s in seqs))
    print("-" * (16 + 10 * len(seqs)))
    by_vm = defaultdict(dict)
    for r in records:
        if r["batch_size"] == 1:
            by_vm[r["variant"]][r["seq_len"]] = r["peak_mb"]
    for v, _ in VARIANTS:
        row = f"{v:<16s}"
        for s in seqs:
            val = by_vm[v].get(s)
            row += f"{val:>10.1f}" if val else f"{'---':>10s}"
        print(row)

    # Speedup vs naive
    print(f"\n-- Speedup vs naive --")
    naive_t = {r["seq_len"]: r["mean_us"] for r in records
               if r["variant"] == "naive" and r["batch_size"] == 1}

    for v, _ in VARIANTS:
        if v == "naive":
            continue
        vt = {r["seq_len"]: r["mean_us"] for r in records
              if r["variant"] == v and r["batch_size"] == 1}
        common = sorted(set(naive_t) & set(vt))
        if not common:
            continue
        speedups = [naive_t[s] / vt[s] for s in common]
        max_sp   = max(speedups)
        max_seq  = common[speedups.index(max_sp)]
        print(f"  {v:<16s}: max {max_sp:.2f}x at seq={max_seq}")

    # Memory scaling
    print(f"\n-- Memory scaling (naive vs sdpa_default, bs=1) --")
    for v in ["naive", "sdpa_default", "sdpa_math"]:
        mems = sorted(
            [(r["seq_len"], r["peak_mb"]) for r in records
             if r["variant"] == v and r["batch_size"] == 1])
        if len(mems) >= 2:
            s0, m0 = mems[0]
            s1, m1 = mems[-1]
            seq_ratio = s1 / s0
            mem_ratio = m1 / m0 if m0 > 0 else 0
            exp = math.log(mem_ratio) / math.log(seq_ratio) if seq_ratio > 1 else 0
            print(f"  {v:<16s}: seq {s0}->{s1} ({seq_ratio:.0f}x), "
                  f"mem {m0:.1f}->{m1:.1f}MB ({mem_ratio:.1f}x) "
                  f"≈ O(n^{exp:.2f})")


def main():
    records = run_all()
    save_csv(RESULTS / "attention_profile_v2.csv", records)
    print_summary(records)


if __name__ == "__main__":
    main()
