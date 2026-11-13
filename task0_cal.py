import time
import multiprocessing as mp
from harness import emit_verify_tag

STUDENT_ID = 210103391
N = 2_000_000


def measure_clock_latency_ns(n: int) -> float:
    clock = time.perf_counter_ns
    for _ in range(1000):        
        clock()
    t0 = clock()
    for _ in range(n):
        clock()
    t1 = clock()
    return (t1 - t0) / n           


if __name__ == "__main__":
    cores = mp.cpu_count()
    latency = measure_clock_latency_ns(N)
    print(f"Logical CPUs (mp.cpu_count): {cores}")
    print(f"Avg perf_counter_ns latency: {latency:.2f} ns over {N} reads")
    print(emit_verify_tag("PHASE0", STUDENT_ID, latency, float(cores)))