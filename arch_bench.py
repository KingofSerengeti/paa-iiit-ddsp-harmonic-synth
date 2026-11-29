"""Native sm_120 build vs the compute_90 PTX build (driver JIT) for the fused kernels.
The arch is chosen in fused_ddsp.py (TORCH_CUDA_ARCH_LIST): nvcc 12.0 -> "9.0+PTX"; nvcc >= 12.8 -> "12.0" (native).
Each build goes to its own TORCH_EXTENSIONS_DIR so the two do not overwrite each other. Same harness as bench_v2.py.
Three builds separate the compiler version from the target (rows appended to arch_results.csv, tagged with the build):
  TORCH_EXTENSIONS_DIR=~/.cache/torch_ext_ptx120 python arch_bench.py ptx_nvcc12.0          (the build used for all earlier results)
  CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH FUSED_ARCH=9.0+PTX \
      TORCH_EXTENSIONS_DIR=~/.cache/torch_ext_ptx128 python arch_bench.py ptx_nvcc12.8
  CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH \
      TORCH_EXTENSIONS_DIR=~/.cache/torch_ext_native128 python arch_bench.py native_nvcc12.8"""
import csv, math, os, sys
import torch
from ddsp_port import harmonic_synthesis, make_controls
import fused_ddsp
from fused_ddsp import fused_harmonic_synthesis
from fused_v2 import fused_v2_synthesis
from bench_fused import measure, SR, HOP
from graphs_bench import loop_ms

LABEL = sys.argv[1]
OUT = "arch_results.csv"

if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| build", LABEL,
          "| TORCH_CUDA_ARCH_LIST", fused_ddsp.ARCH, "| nvcc", fused_ddsp._NVCC)
    rows = []
    for B, K, T in [(1, 100, 1024), (8, 100, 64000), (1, 100, 640000), (32, 100, 64000)]:
        f0, amp, dist = make_controls(B, K, T // HOP, SR)
        with torch.no_grad():
            ref = torch.cat([harmonic_synthesis(f0[i:i+1].double(), amp[i:i+1].double(), dist[i:i+1].double(),
                                                T, SR, "window", False) for i in range(B)])
        active = (f0 * torch.arange(1, K + 1, device=f0.device) < SR / 2).float().mean().item()
        impls = {"v1": lambda: fused_harmonic_synthesis(f0, amp, dist, T, SR),
                 "v2": lambda: fused_v2_synthesis(f0, amp, dist, T, SR),
                 "v2_fastsin": lambda: fused_v2_synthesis(f0, amp, dist, T, SR, fast_sin=True)}
        for name, fn in impls.items():
            r = measure(name, fn, B, K, T, ref, active)
            r["ms_loop"] = round(loop_ms(fn), 4)
            r["snr_db"] = round(-20 * math.log10(float(r["rel_l2_err"])), 1)
            r = {"build": LABEL, "arch": fused_ddsp.ARCH, "nvcc": "%d.%d" % fused_ddsp._NVCC, **r}
            rows.append(r); print(r); sys.stdout.flush()
        del ref; torch.cuda.empty_cache()
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        if new: w.writeheader()
        w.writerows(rows)
    print("appended", OUT)
