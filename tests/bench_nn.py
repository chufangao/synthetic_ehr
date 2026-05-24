"""Microbenchmark + parity check for _pairwise_min_hamming CPU vs GPU.

Synthesizes a MIMIC-sized pack (N=10K patients, max_visits=70, n_words=5),
runs both implementations, asserts bit-exact equality, prints timings.

Usage:
    python bench_nn.py                        # default sizes
    python bench_nn.py --n-ref 5000 --n-query 500
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from eval import _pairwise_min_hamming_cpu, _pairwise_min_hamming_gpu


def synth_pack(n, max_visits, n_words, p_bit=0.05, seed=0):
    """Make sparse uint64 bitmasks: each bit set independently with prob p_bit."""
    rng = np.random.default_rng(seed)
    bits = (rng.random((n, max_visits, n_words, 64)) < p_bit).astype(np.uint64)
    weights = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    pack = (bits * weights).sum(axis=-1).astype(np.uint64)
    lens = rng.integers(1, max_visits + 1, size=n).astype(np.int32)
    for i, L in enumerate(lens):
        pack[i, L:, :] = 0
    return pack, lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ref", type=int, default=10000)
    ap.add_argument("--n-query", type=int, default=500)
    ap.add_argument("--max-visits", type=int, default=70)
    ap.add_argument("--n-words", type=int, default=5)
    args = ap.parse_args()

    print(f"Synthesizing: ref={args.n_ref}, query={args.n_query}, "
          f"max_visits={args.max_visits}, n_words={args.n_words}")
    r_pack, r_lens = synth_pack(args.n_ref,   args.max_visits, args.n_words, seed=1)
    q_pack, q_lens = synth_pack(args.n_query, args.max_visits, args.n_words, seed=2)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; this benchmark requires a GPU.")

    print("\nWarming up GPU...")
    _ = _pairwise_min_hamming_gpu(q_pack[:8], q_lens[:8], r_pack[:128], r_lens[:128])
    torch.cuda.synchronize()

    print("Running GPU path...")
    t0 = time.perf_counter()
    out_gpu = _pairwise_min_hamming_gpu(q_pack, q_lens, r_pack, r_lens)
    torch.cuda.synchronize()
    gpu_s = time.perf_counter() - t0
    print(f"  GPU: {gpu_s:.3f} s")
    mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f"  GPU peak memory: {mem_mb:.1f} MB")

    print("Running CPU path (this is the slow one)...")
    t0 = time.perf_counter()
    out_cpu = _pairwise_min_hamming_cpu(q_pack, q_lens, r_pack, r_lens)
    cpu_s = time.perf_counter() - t0
    print(f"  CPU: {cpu_s:.3f} s")

    assert np.array_equal(out_cpu, out_gpu), "CPU vs GPU mismatch!"
    print(f"\nParity OK ({len(out_cpu)} queries identical).")
    print(f"Speedup: {cpu_s / gpu_s:.1f}x")
    print(f"NNAAR + MIA total has 5 such calls — projected per-eval savings: "
          f"{5 * (cpu_s - gpu_s):.1f} s")


if __name__ == "__main__":
    main()
