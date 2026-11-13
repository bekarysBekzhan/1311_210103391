import argparse
import math
import multiprocessing as mp
import statistics
import time

from harness import run_benchmark, emit_verify_tag
from task1_falsesharing import detect_pphys   # reuse physical-core detection

STUDENT_ID = 210103391     
N_STRONG = 1_600_000      
N0_WEAK = 250_000         
SERIAL_FRAC = 0.05         
B_ITERS = 35              


# ---------------- Stage A: serial prefix filter (parent process) ----------------
def stage_a(n: int) -> float:
    """12 transcendental ops (6 x [sin + sqrt]) per element over first 5% of n."""
    total = 0.0
    sin, sqrt = math.sin, math.sqrt
    for i in range(int(SERIAL_FRAC * n)):
        x = (i % 1000) * 0.001 + 0.1
        for _ in range(6):
            x = sqrt(abs(sin(x)) + 1.0)     # 2 transcendental ops
        if x > 1.0:                          # deterministic prefix filter
            total += x
    return total


# ---------------- Stage B: parallel kernel (module top level for spawn) ----------------
def stage_b_chunk(bounds):
    start, end = bounds
    sin, cos = math.sin, math.cos
    acc = 0.0
    for i in range(start, end):
        v = (i % 1000) * 0.001 + 0.1
        for _ in range(B_ITERS):
            v = v * 0.999 + 0.5 + sin(v) * cos(v) * 0.01   # multiply-add + trig
        acc += v
    return acc   # returned to parent; no shared writes


def make_chunks(n: int, p: int):
    base, rem = divmod(n, p)
    chunks, start = [], 0
    for t in range(p):
        end = start + base + (1 if t < rem else 0)
        chunks.append((start, end))
        start = end
    return chunks


def run_trial(n: int, p: int):
    """Benchmark one (N, p) point. Pool is created outside the timed region."""
    stage_a_ms = []
    with mp.Pool(processes=p) as pool:
        pool.map(stage_b_chunk, [(0, 10)] * p, chunksize=1)   # make sure workers are up
        chunks = make_chunks(n, p)

        def trial():
            t0 = time.perf_counter_ns()
            stage_a(n)
            stage_a_ms.append((time.perf_counter_ns() - t0) / 1e6)
            pool.map(stage_b_chunk, chunks, chunksize=1)

        stats = run_benchmark(trial, warmup_runs=2, timed_runs=7)
    a_med = statistics.median(stage_a_ms[2:])    # drop the 2 warm-up runs
    return stats.median_ms, stats.iqr_ms, a_med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pphys", type=int, default=None)
    ap.add_argument("--N", type=int, default=N_STRONG)
    ap.add_argument("--N0", type=int, default=N0_WEAK)
    args = ap.parse_args()

    plog = mp.cpu_count()
    pphys = args.pphys or detect_pphys()
    print(f"P_log = {plog}, P_phys = {pphys}, N = {args.N}, N0 = {args.N0}\n")
    ps = list(range(1, plog + 1))

    # ---------------- Experiment 2A: strong scaling ----------------
    print("Experiment 2A: strong scaling (fixed N)")
    print(f"{'p':>3} {'T_ms':>12} {'IQR_ms':>10} {'S':>8} {'E':>8} {'marginal':>9}")
    T, a1, S = {}, None, {}
    for p in ps:
        t, iqr, a_med = run_trial(args.N, p)
        T[p] = t
        if p == 1:
            a1 = a_med
        S[p] = T[1] / t
        marg = S[p] - S[p - 1] if p > 1 else float("nan")
        print(f"{p:>3} {t:>12.2f} {iqr:>10.2f} {S[p]:>8.3f} {S[p] / p:>8.3f} {marg:>9.3f}",
              flush=True)

    # ---------------- Experiment 2B: weak scaling ----------------
    print("\nExperiment 2B: weak scaling (N = p * N0)")
    print(f"{'p':>3} {'N':>10} {'T_ms':>12} {'IQR_ms':>10} {'E_weak':>8} {'alpha':>8} {'S_Gust':>8}")
    TW, S_gust = {}, {}
    for p in ps:
        n = p * args.N0
        t, iqr, a_med = run_trial(n, p)
        TW[p] = t
        alpha = a_med / t
        S_gust[p] = p - alpha * (p - 1)
        print(f"{p:>3} {n:>10} {t:>12.2f} {iqr:>10.2f} {TW[1] / t:>8.3f} {alpha:>8.4f} {S_gust[p]:>8.3f}",
              flush=True)

    # ---------------- Analytical deliverables ----------------
    s = a1 / T[1]
    s_inf = 1.0 / s
    s_amdahl_plog = 1.0 / (s + (1 - s) / plog)
    print("\n--- Deliverable 1: serial fraction & Amdahl bound ---")
    print(f"T_StageA(1) = {a1:.2f} ms, T_strong(1) = {T[1]:.2f} ms")
    print(f"s = {s:.5f}")
    print(f"Amdahl S_inf = 1/s = {s_inf:.2f}")
    print(f"Amdahl S({plog}) = {s_amdahl_plog:.3f}   observed S_strong({plog}) = {S[plog]:.3f}")
    print(f"Gustafson scaled speedup at p={plog} (s as alpha) = {plog - s * (plog - 1):.3f}")

    print("\n--- Deliverable 2: SMT / hybrid boundary ---")
    if 2 <= pphys < plog:
        before = S[pphys] - S[pphys - 1]      # marginal gain of the last physical core
        after = S[pphys + 1] - S[pphys]       # marginal gain of the first SMT worker
        drop = (before - after) / before * 100 if before else float("nan")
        print(f"Marginal speedup at p={pphys}   (last physical core): {before:.3f}")
        print(f"Marginal speedup at p={pphys + 1} (first SMT worker):  {after:.3f}")
        print(f"Drop in marginal speedup per added worker: {drop:.1f}%")
    else:
        print("P_phys >= P_log (no SMT) or P_phys < 2: compare the marginal column "
              "around your P-core/E-core boundary by hand.")

    print()
    print(emit_verify_tag("PHASE2", STUDENT_ID, S[plog], S_gust[plog]))


if __name__ == "__main__":
    main()
