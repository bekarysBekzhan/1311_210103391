import argparse
import ctypes
import multiprocessing as mp
import os
import subprocess
import sys
from multiprocessing import shared_memory

from harness import run_benchmark, emit_verify_tag

STUDENT_ID = 210103391
M_TOTAL = 24_000_000    
SHM_SIZE = 4096        


def fs_worker(shm_name: str, slot_idx: int, iters: int) -> None:
    shm = shared_memory.SharedMemory(name=shm_name)
    n_slots = len(shm.buf) // 8
    arr = (ctypes.c_uint64 * n_slots).from_buffer(shm.buf)
    acc = arr[slot_idx]
    mask = 0xFFFFFFFFFFFFFFFF
    mult = 6364136223846793005
    for i in range(iters):
        acc = (acc * mult + (i | 1)) & mask
        arr[slot_idx] = acc 
    del arr  
    shm.close()


def run_once(p: int, stride: int, m_total: int) -> None:
    """Spawn p workers, each doing m_total/p iterations, and wait for them."""
    size = max(SHM_SIZE, p * stride * 8)   # grow only if p*stride would overflow 4096 B
    shm = shared_memory.SharedMemory(create=True, size=size)
    try:
        shm.buf[:] = bytes(len(shm.buf))   # zero the block
        iters = m_total // p
        procs = [mp.Process(target=fs_worker, args=(shm.name, t * stride, iters))
                 for t in range(p)]
        for pr in procs:
            pr.start()
        for pr in procs:
            pr.join()
    finally:
        shm.close()
        shm.unlink()


def bench(p: int, stride: int, m_total: int):
    return run_benchmark(lambda: run_once(p, stride, m_total),
                         warmup_runs=2, timed_runs=7)


def detect_pphys() -> int:
    """Best-effort physical core count without third-party packages."""
    logical = mp.cpu_count()
    try:
        if sys.platform.startswith("win"):
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "NumberOfCores"], text=True,
                stderr=subprocess.DEVNULL)
            n = sum(int(x) for x in out.split() if x.isdigit())
            if n:
                return n
        elif sys.platform == "darwin":
            return int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True))
        else:
            out = subprocess.check_output(["lscpu", "-p=CORE,SOCKET"], text=True)
            pairs = {tuple(l.split(",")) for l in out.splitlines() if not l.startswith("#")}
            if pairs:
                return len(pairs)
    except Exception:
        pass
    return max(1, logical // 2)


def p_list(plog: int):
    ps, p = [], 1
    while p <= plog:
        ps.append(p)
        p *= 2
    if ps[-1] != plog:
        ps.append(plog)
    return ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pphys", type=int, default=None)
    ap.add_argument("--M", type=int, default=M_TOTAL)
    args = ap.parse_args()

    plog = mp.cpu_count()
    pphys = args.pphys or detect_pphys()
    m = args.M
    print(f"P_log = {plog}, P_phys = {pphys}, M = {m}\n")

    # ---- Table 1A: stride sweep at p = Pphys ----
    print(f"Table 1A: stride sweep at p = {pphys}")
    print(f"{'stride':>6} {'bytes':>6} {'median_ms':>12} {'IQR_ms':>10} {'Mops/s':>10}")
    med_by_stride = {}
    for stride in (1, 2, 4, 8, 16, 32):
        s = bench(pphys, stride, m)
        med_by_stride[stride] = s.median_ms
        mops = m / (s.median_ms * 1e3)
        print(f"{stride:>6} {stride * 8:>6} {s.median_ms:>12.2f} {s.iqr_ms:>10.2f} {mops:>10.2f}",
              flush=True)

    # ---- Table 1B: process scaling for stride 1 and 16 ----
    results = {}
    for stride in (1, 16):
        print(f"\nTable 1B: scaling, stride = {stride} ({stride * 8} B)")
        print(f"{'p':>4} {'median_ms':>12} {'IQR_ms':>10} {'Sp':>8} {'Ep':>8} {'e(p)':>10}")
        t1 = None
        for p in p_list(plog):
            s = bench(p, stride, m)
            if p == 1:
                t1 = s.median_ms
            sp = t1 / s.median_ms
            ep = sp / p
            e = (1 / sp - 1 / p) / (1 - 1 / p) if p >= 2 else float("nan")
            results[(stride, p)] = s.median_ms
            print(f"{p:>4} {s.median_ms:>12.2f} {s.iqr_ms:>10.2f} {sp:>8.3f} {ep:>8.3f} {e:>10.4f}",
                  flush=True)

    # ---- Verify tag (stride 1 and 16 medians at p = Pphys) ----
    # Re-use the Table 1A medians; fall back to the scaling sweep if needed.
    m1 = med_by_stride[1]
    m16 = med_by_stride[16]
    print()
    print(emit_verify_tag("PHASE1", STUDENT_ID, m1, m16))


if __name__ == "__main__":
    main()
