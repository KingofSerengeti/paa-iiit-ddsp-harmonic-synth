"""Training-step benchmark: forward + backward of the harmonic synthesizer.
One step = y = synth(f0, amp, dist); L = sum(y * G); torch.autograd.grad(L, (f0, amp, dist)). All three inputs need gradients.
Implementations: faithful_angular_eager (fp32 port, angular cumsum), faithful_angular_compile (torch.compile of the same; the
backward is compiled by AOTAutograd), v2 and v2_fastsin (fused_v2_grad.py, backward version 2), v2_bwd1 (first backward version).
grad_results_bwd1*.csv are the earlier runs of this script, made before version 2 existed (their "v2" rows are version 1). Same timing / energy helpers as bench_fused.py.
peak_extra_MB = peak allocated memory during the step above the memory before it (inputs, G already allocated).
ms_median is the CUDA-event time of one step and includes CPU time (Python autograd, small launches). gpu_ms is the summed
duration of all GPU kernels of one step (torch.profiler, 10 steps / 10): the GPU work alone. ms_loop = 50 queued steps / 50.
Run:  python bench_grad_v2.py 2>&1 | tee bench_grad_v2_log.txt          (writes grad_results.csv; --out for repeats)"""
import csv, sys
import torch
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64
from baseline_ddsp import time_ms, energy_mj
from ddsp_port import harmonic_synthesis, make_controls
from fused_v2_grad import fused_v2_synthesis_grad
from bench_fused import SR, HOP
from torch.profiler import profile, ProfilerActivity


def loop_ms(fn, n=50):
    """n queued steps / n, with autograd enabled (graphs_bench.loop_ms runs under no_grad)."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record(); e.synchronize()
    return s.elapsed_time(e) / n


def gpu_ms(fn, n=10):
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    return sum(e.device_time for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA) / 1000 / n

OUT = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "grad_results.csv"


def angular(f0, amp, dist, T):
    return harmonic_synthesis(f0, amp, dist, T, SR, "window", True)


def step_fn(synth, f0, amp, dist, G):
    x = [t.detach().clone().requires_grad_(True) for t in (f0, amp, dist)]

    def step():
        y = synth(*x)
        return torch.autograd.grad((y * G).sum(), x)
    return step


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    rows = []
    for B, K, T in [(1, 100, 16000), (8, 100, 64000), (16, 100, 64000), (32, 100, 64000)]:
        f0, amp, dist = make_controls(B, K, T // HOP, SR)
        G = torch.randn(B, T, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7))
        builders = {
            "faithful_angular_eager": lambda: (lambda a, b, c: angular(a, b, c, T)),
            "faithful_angular_compile": lambda: (lambda a, b, c, fn=torch.compile(angular, dynamic=False): fn(a, b, c, T)),
            "v2": lambda: (lambda a, b, c: fused_v2_synthesis_grad(a, b, c, T, SR)),
            "v2_fastsin": lambda: (lambda a, b, c: fused_v2_synthesis_grad(a, b, c, T, SR, fast_sin=True)),
            "v2_bwd1": lambda: (lambda a, b, c: fused_v2_synthesis_grad(a, b, c, T, SR, bwd=1)),
        }
        for name, build in builders.items():
            torch._dynamo.reset(); torch.cuda.empty_cache()
            try:
                fn = step_fn(build(), f0, amp, dist, G)
                fn(); torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                ms, sd = time_ms(fn, warmup=5, iters=30)
                peak = (torch.cuda.max_memory_allocated() - base) / 2**20
                emj, esd = energy_mj(fn, ms)
                r = dict(impl=name, B=B, K=K, T=T, ms_median=round(ms, 4), ms_std=round(sd, 4),
                         ms_loop=round(loop_ms(fn, n=50), 4), gpu_ms=round(gpu_ms(fn), 4), peak_extra_MB=round(peak, 1),
                         energy_mJ=round(emj, 3), energy_std=round(esd, 3))
                rows.append(r); print(r); sys.stdout.flush()
            except Exception as e:
                print("FAILED", name, B, K, T, "->", repr(e)[:200]); sys.stdout.flush()
            fn = None; torch.cuda.empty_cache()
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("wrote", OUT)
