"""Nsight Compute profile of one call per implementation at (B,K,T) = (8,100,64000).
The call is warmed up (builds / torch.compile) outside the profiled range; only the kernels of one call, between
cudaProfilerStart and cudaProfilerStop, are profiled (--profile-from-start off).
Run (one implementation per ncu process; reports go to profiles/, which is gitignored for *.ncu-rep):
  ncu --set full --profile-from-start off -o profiles/ncu_<impl> -f python profile_ncu.py <impl>
  impl: compile | v1 | v2 | v2_fastsin
Then:  python profile_ncu.py --summary   (reads the reports with `ncu --import` and writes ncu_summary.csv)"""
import csv, os, subprocess, sys

NCU = os.environ.get("NCU", "/usr/local/cuda-12.8/bin/ncu")
IMPLS = ["compile", "v1", "v2", "v2_fastsin"]
METRICS = {   # Nsight Compute "details" page: (section, metric name) -> column
    ("GPU Speed Of Light Throughput", "Duration"): "duration",
    ("GPU Speed Of Light Throughput", "Compute (SM) Throughput"): "sm_throughput_pct",
    ("GPU Speed Of Light Throughput", "Memory Throughput"): "mem_throughput_pct",
    ("GPU Speed Of Light Throughput", "DRAM Throughput"): "dram_throughput_pct",
    ("Memory Workload Analysis", "Memory Throughput"): "dram_bandwidth",
    ("Occupancy", "Achieved Occupancy"): "achieved_occupancy_pct",
    ("Occupancy", "Theoretical Occupancy"): "theoretical_occupancy_pct",
    ("Launch Statistics", "Registers Per Thread"): "registers_per_thread",
    ("Launch Statistics", "Grid Size"): "grid_size",
    ("Launch Statistics", "Block Size"): "block_size",
    ("Compute Workload Analysis", "Executed Ipc Active"): "ipc_active",
    ("Instruction Statistics", "Executed Instructions"): "executed_instructions",
}


def run(impl):
    import torch
    import torch._dynamo
    from ddsp_port import make_controls
    from bench_fused import angular, SR, HOP
    from fused_ddsp import fused_harmonic_synthesis
    from fused_v2 import fused_v2_synthesis
    B, K, T = 8, 100, 64000
    f0, amp, dist = make_controls(B, K, T // HOP, SR)
    fn = {"compile": lambda c=torch.compile(angular, dynamic=False): c(f0, amp, dist, T),
          "v1": lambda: fused_harmonic_synthesis(f0, amp, dist, T, SR),
          "v2": lambda: fused_v2_synthesis(f0, amp, dist, T, SR),
          "v2_fastsin": lambda: fused_v2_synthesis(f0, amp, dist, T, SR, fast_sin=True)}[impl]
    with torch.no_grad():
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        fn()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


def summary():
    rows = []
    for impl in IMPLS:
        rep = f"profiles/ncu_{impl}.ncu-rep"
        if not os.path.exists(rep):
            print("missing", rep); continue
        out = subprocess.run([NCU, "--import", rep, "--page", "details", "--csv"], capture_output=True, text=True).stdout
        kern = {}
        for r in csv.DictReader(out.splitlines()):
            key = (r["ID"], r["Kernel Name"])
            d = kern.setdefault(key, {"impl": impl, "kernel_id": r["ID"], "kernel": r["Kernel Name"][:60]})
            col = METRICS.get((r["Section Name"], r["Metric Name"]))
            if col and col not in d:
                d[col] = f'{r["Metric Value"]} {r["Metric Unit"]}'.strip()
        rows += list(kern.values())
    cols = ["impl", "kernel_id", "kernel"] + list(dict.fromkeys(METRICS.values()))
    with open("ncu_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    for r in rows:
        print({c: r.get(c, "") for c in cols})
    print("wrote ncu_summary.csv")


if __name__ == "__main__":
    summary() if sys.argv[1] == "--summary" else run(sys.argv[1])
