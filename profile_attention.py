"""
Attention Kernel Profiler
Measures GPU cost of attention variants vs sequence length.

Variants:
1. naive_math     -- manual Q @ K^T / sqrt(d) -> softmax -> @ V
2. sdpa_default   -- torch.nn.functional.scaled_dot_product_attention (auto-selects backend)
3. sdpa_causal    -- SDPA with causal mask (is_causal=True)
4. sdpa_math      -- force math backend (no flash)
5. sliding_window -- attention with a fixed window of w tokens
6. gqa            -- grouped query attention (fewer KV heads)

Metrics:
- time_us per call
- memory_mb allocated
- FLOPS estimate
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

# Attention configs
SEQ_LENGTHS   = [64, 128, 256, 512, 1024]
BATCH_SIZES   = [1, 4]
N_HEADS       = 12        # GPT-2 style
D_HEAD        = 64        # head dimension
D_MODEL       = N_HEADS * D_HEAD   # 768

WINDOW_SIZE   = 128       # for sliding window
GQA_KV_HEADS  = 4         # for GQA (fewer KV heads than Q heads)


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


def make_qkv(batch, seq, n_heads, d_head, n_kv_heads=None):
    """Create Q, K, V tensors."""
    if n_kv_heads is None:
        n_kv_heads = n_heads
    Q = torch.randn(batch, n_heads,   seq, d_head, device=DEVICE, dtype=DTYPE)
    K = torch.randn(batch, n_kv_heads, seq, d_head, device=DEVICE, dtype=DTYPE)
    V = torch.randn(batch, n_kv_heads, seq, d_head, device=DEVICE, dtype=DTYPE)
    return Q, K, V


# ── Attention variants ────────────────────────────────────────────────────────

@torch.no_grad()
def naive_attention(Q, K, V):
    """Manual attention: O(n^2) memory."""
    scale = 1.0 / math.sqrt(Q.shape[-1])
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
    # causal mask
    seq = Q.shape[-2]
    mask = torch.triu(torch.ones(seq, seq, device=DEVICE, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, V)


@torch.no_grad()
def sdpa_default(Q, K, V):
    """PyTorch SDPA — auto-selects FlashAttention if available."""
    return F.scaled_dot_product_attention(Q, K, V, is_causal=True)


@torch.no_grad()
def sdpa_math(Q, K, V):
    """SDPA forced to math backend (no FlashAttention)."""
    with torch.backends.cuda.sdp_kernel(
        enable_flash=False, enable_math=True, enable_mem_efficient=False):
        return F.scaled_dot_product_attention(Q, K, V, is_causal=True)


@torch.no_grad()
def sdpa_mem_efficient(Q, K, V):
    """SDPA with memory-efficient backend."""
    try:
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_math=False, enable_mem_efficient=True):
            return F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    except Exception:
        return sdpa_default(Q, K, V)


@torch.no_grad()
def sliding_window_attention(Q, K, V, window=128):
    """Attention restricted to last `window` tokens."""
    seq = Q.shape[-2]
    scale = 1.0 / math.sqrt(Q.shape[-1])
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale

    # Causal mask
    causal = torch.triu(
        torch.ones(seq, seq, device=DEVICE, dtype=torch.bool), diagonal=1)

    # Window mask: tokens more than `window` positions back are masked
    positions = torch.arange(seq, device=DEVICE)
    window_mask = (positions.unsqueeze(0) - positions.unsqueeze(1)) < -window

    mask = causal | window_mask
    scores = scores.masked_fill(mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, V)


@torch.no_grad()
def gqa_attention(Q, K, V):
    """
    Grouped Query Attention: n_heads Q, n_kv_heads K/V.
    Expands K/V to match Q head count before SDPA.
    """
    n_heads    = Q.shape[1]
    n_kv_heads = K.shape[1]
    groups     = n_heads // n_kv_heads

    # Expand K and V: [batch, n_kv_heads, seq, d] -> [batch, n_heads, seq, d]
    K_exp = K.repeat_interleave(groups, dim=1)
    V_exp = V.repeat_interleave(groups, dim=1)

    return F.scaled_dot_product_attention(Q, K_exp, V_exp, is_causal=True)


# ── Measurement ───────────────────────────────────────────────────────────────

VARIANTS = {
    "naive":        lambda Q, K, V: naive_attention(Q, K, V),
    "sdpa_default": lambda Q, K, V: sdpa_default(Q, K, V),
    "sdpa_math":    lambda Q, K, V: sdpa_math(Q, K, V),
    "sdpa_memeff":  lambda Q, K, V: sdpa_mem_efficient(Q, K, V),
    "sliding_w128": lambda Q, K, V: sliding_window_attention(Q, K, V, WINDOW_SIZE),
    "gqa_4kv":      None,  # special: uses different K/V heads
}


def measure_variant(name, batch, seq):
    """Measure one attention variant. Returns dict of metrics."""
    cleanup()

    is_gqa = (name == "gqa_4kv")

    if is_gqa:
        Q, K, V = make_qkv(batch, seq, N_HEADS, D_HEAD, n_kv_heads=GQA_KV_HEADS)
        fn = lambda Q, K, V: gqa_attention(Q, K, V)
    else:
        Q, K, V = make_qkv(batch, seq, N_HEADS, D_HEAD)
        fn = VARIANTS[name]

    # Warmup
    for _ in range(WARMUP):
        out = fn(Q, K, V)
    torch.cuda.synchronize()

    # Measure time
    times = []
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn(Q, K, V)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)

    # Measure peak memory for this op
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    _ = fn(Q, K, V)
    torch.cuda.synchronize()
    peak_mb = torch.cuda.max_memory_allocated() / 1024**2

    del Q, K, V, out
    cleanup()

    # Theoretical FLOPS: 2 * batch * n_heads * seq^2 * d_head (QK^T + AV)
    flops = 2 * batch * N_HEADS * seq * seq * D_HEAD * 2
    mean_us = statistics.mean(times)
    tflops = (flops / 1e12) / (mean_us / 1e6) if mean_us > 0 else 0.0

    return {
        "mean_us":  round(mean_us, 1),
        "std_us":   round(statistics.stdev(times), 1),
        "min_us":   round(min(times), 1),
        "max_us":   round(max(times), 1),
        "peak_mb":  round(peak_mb, 1),
        "tflops":   round(tflops, 4),
    }


def run_all():
    print("=" * 72)
    print("ATTENTION KERNEL PROFILER")
    print(f"Device: {DEVICE}  Dtype: {DTYPE}")
    print(f"n_heads={N_HEADS}  d_head={D_HEAD}  d_model={D_MODEL}")
    print(f"Warmup: {WARMUP}  Repeats: {REPEATS}")
    print("=" * 72)

    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"VRAM: {total_gb:.1f} GB")

    # Check which SDPA backends are available
    print("\n-- SDPA backend availability --")
    try:
        with torch.backends.cuda.sdp_kernel(enable_flash=True,
                                            enable_math=False,
                                            enable_mem_efficient=False):
            q = torch.randn(1, 1, 8, 8, device=DEVICE, dtype=DTYPE)
            F.scaled_dot_product_attention(q, q, q, is_causal=True)
            print("  FlashAttention: AVAILABLE")
            flash_available = True
    except Exception as e:
        print(f"  FlashAttention: NOT available ({str(e)[:60]})")
        flash_available = False

    records = []

    for variant in VARIANTS:
        print(f"\n{'='*72}")
        print(f"VARIANT: {variant}")
        print(f"{'='*72}")
        print(f"  {'seq':>6s} {'bs':>4s} {'mean us':>9s} {'std':>7s} "
              f"{'peak MB':>9s} {'TFLOPS':>8s}")
        print(f"  {'-'*48}")

        for seq in SEQ_LENGTHS:
            for bs in BATCH_SIZES:
                label = f"seq={seq} bs={bs}"
                try:
                    r = measure_variant(variant, bs, seq)
                    records.append({
                        "variant": variant,
                        "seq_len": seq,
                        "batch_size": bs,
                        "n_heads": N_HEADS,
                        "d_head": D_HEAD,
                        **r,
                    })
                    print(f"  {seq:>6d} {bs:>4d} "
                          f"{r['mean_us']:>9.1f} "
                          f"{r['std_us']:>6.1f} "
                          f"{r['peak_mb']:>9.1f} "
                          f"{r['tflops']:>8.4f}")
                except Exception as e:
                    print(f"  {seq:>6d} {bs:>4d}  SKIP: {str(e)[:50]}")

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
    print("SUMMARY: MEAN TIME (us) BY VARIANT AND SEQ_LEN (batch_size=1)")
    print("=" * 72)

    from collections import defaultdict
    by_variant = defaultdict(dict)
    for r in records:
        if r["batch_size"] == 1:
            by_variant[r["variant"]][r["seq_len"]] = r["mean_us"]

    seqs = sorted(SEQ_LENGTHS)
    header = f"{'Variant':<16s}" + "".join(f"{'seq='+str(s):>10s}" for s in seqs)
    print(f"\n{header}")
    print("-" * (16 + 10 * len(seqs)))

    for variant in VARIANTS:
        if variant not in by_variant:
            continue
        row = f"{variant:<16s}"
        for s in seqs:
            val = by_variant[variant].get(s)
            if val is not None:
                row += f"{val:>10.1f}"
            else:
                row += f"{'---':>10s}"
        print(row)

    # Speedup of sdpa_default vs naive
    print("\n-- Speedup: sdpa_default vs naive_math (bs=1) --")
    print(f"  {'seq':>6s} {'naive us':>10s} {'sdpa us':>10s} {'speedup':>10s}")
    print(f"  {'-'*40}")

    naive  = {r["seq_len"]: r["mean_us"] for r in records
              if r["variant"] == "naive" and r["batch_size"] == 1}
    sdpa   = {r["seq_len"]: r["mean_us"] for r in records
              if r["variant"] == "sdpa_default" and r["batch_size"] == 1}

    for s in seqs:
        if s in naive and s in sdpa:
            sp = naive[s] / sdpa[s] if sdpa[s] > 0 else 0
            print(f"  {s:>6d} {naive[s]:>10.1f} {sdpa[s]:>10.1f} {sp:>9.2f}x")

    # Memory comparison
    print("\n-- Peak memory (MB) by variant and seq_len (bs=1) --")
    print(f"  {'Variant':<16s}" + "".join(f"{'seq='+str(s):>10s}" for s in seqs))
    print(f"  {'-'*(16 + 10*len(seqs))}")

    by_variant_mem = defaultdict(dict)
    for r in records:
        if r["batch_size"] == 1:
            by_variant_mem[r["variant"]][r["seq_len"]] = r["peak_mb"]

    for variant in VARIANTS:
        if variant not in by_variant_mem:
            continue
        row = f"  {variant:<16s}"
        for s in seqs:
            val = by_variant_mem[variant].get(s)
            row += f"{val:>10.1f}" if val is not None else f"{'---':>10s}"
        print(row)

    print("\n-- Key findings --")

    # Does sdpa beat naive?
    if naive and sdpa:
        speedups = [naive[s]/sdpa[s] for s in seqs if s in naive and s in sdpa]
        if speedups:
            best_sp = max(speedups)
            best_seq = seqs[speedups.index(best_sp)]
            print(f"  1. SDPA best speedup over naive: {best_sp:.2f}x at seq={best_seq}")

    # Memory scaling: does naive use more than SDPA?
    naive_mem  = {r["seq_len"]: r["peak_mb"] for r in records
                  if r["variant"] == "naive" and r["batch_size"] == 1}
    sdpa_mem   = {r["seq_len"]: r["peak_mb"] for r in records
                  if r["variant"] == "sdpa_default" and r["batch_size"] == 1}

    if naive_mem and sdpa_mem:
        for s in seqs:
            if s in naive_mem and s in sdpa_mem and sdpa_mem[s] > 0:
                ratio = naive_mem[s] / sdpa_mem[s]
                print(f"  2. seq={s}: naive uses {ratio:.2f}x more memory than SDPA")
                if ratio > 1.5:
                    break

    # GQA memory vs standard
    gqa_mem = {r["seq_len"]: r["peak_mb"] for r in records
               if r["variant"] == "gqa_4kv" and r["batch_size"] == 1}
    if gqa_mem and sdpa_mem:
        for s in seqs:
            if s in gqa_mem and s in sdpa_mem and sdpa_mem[s] > 0:
                ratio = gqa_mem[s] / sdpa_mem[s]
                print(f"  3. seq={s}: GQA uses {ratio:.2f}x memory vs MHA")
                if s >= 256:
                    break


def main():
    records = run_all()
    save_csv(RESULTS / "attention_profile.csv", records)
    print_summary(records)


if __name__ == "__main__":
    main()
