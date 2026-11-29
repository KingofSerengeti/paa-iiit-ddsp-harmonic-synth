"""Benchmark of the ORIGINAL TensorFlow DDSP code (ddsp/ddsp/core.py, harmonic_synthesis) on the GPU, three ways:
eager, tf.function (graph), tf.function(jit_compile=True) (XLA). Both DDSP phase paths: default tf.cumsum and angular_cumsum.
Forward call and training step (gradients of sum(y*G) w.r.t. f0, amplitudes, harmonic distribution, via tf.GradientTape).
TensorFlow 2.21 has no precompiled kernels for sm_120 (RTX 5070): its CUDA kernels are JIT-compiled from PTX on first use.
Steps (TensorFlow and PyTorch live in different virtualenvs):
  1) torch env:  python tf_bench.py gen        -> tf_in_<B>_<K>_<T>.npz (make_controls inputs, G, fp64 port output)
  2) tf env:     PATH=/usr/local/cuda-12.8/bin:$PATH XLA_FLAGS=--xla_gpu_cuda_data_dir=/usr/local/cuda-12.8 \
                CUDA_CACHE_MAXSIZE=4294967296 ~/tf-gpu-env/bin/python tf_bench.py run 2>&1 | tee tf_bench_log.txt  -> tf_results.csv
Timing as in the PyTorch benchmarks: ms_loop = N queued calls / N, synchronised once at the end (scalar copy to host);
ms_call = median over 30 single calls, each synchronised. Peak memory from tf.config.experimental.get_memory_info.
Energy: NVML board energy over >= 1 s of back-to-back calls (CLEAR repetition idea), as baseline_ddsp.energy_mj."""
import csv, os, statistics, sys, time
import numpy as np

CFGS = [(1, 100, 16000), (8, 100, 64000), (16, 100, 64000)]
SR, HOP = 16000, 64


def gen():
    import torch
    from ddsp_port import harmonic_synthesis, make_controls
    for B, K, T in CFGS:
        f0, amp, dist = make_controls(B, K, T // HOP, SR)
        G = torch.randn(B, T, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7))
        with torch.no_grad():
            ref = torch.cat([harmonic_synthesis(f0[i:i+1].double(), amp[i:i+1].double(), dist[i:i+1].double(), T, SR, "window", False)
                             for i in range(B)])
        np.savez(f"tf_in_{B}_{K}_{T}.npz", f0=f0.cpu().numpy(), amp=amp.cpu().numpy(), dist=dist.cpu().numpy(),
                 G=G.cpu().numpy(), ref=ref.cpu().numpy())
        print("wrote", f"tf_in_{B}_{K}_{T}.npz")


def run():
    import importlib.util
    import tensorflow as tf
    import pynvml
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    spec = importlib.util.spec_from_file_location("ddsp_core", "ddsp/ddsp/core.py")
    core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    print("TF", tf.__version__, tf.config.list_physical_devices("GPU"), "| GPU", pynvml.nvmlDeviceGetName(h))

    def sync(x):
        return float(tf.reduce_sum(x[0] if isinstance(x, (list, tuple)) else x).numpy())

    def energy_mj(fn, ms):
        n = max(20, int(1000 / max(ms, 1e-3)))
        out = []
        for _ in range(5):
            sync(fn()); e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
            for _ in range(n):
                y = fn()
            sync(y); e1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
            out.append((e1 - e0) / n)
        return statistics.median(out)

    rows = []
    for B, K, T in CFGS:
        d = np.load(f"tf_in_{B}_{K}_{T}.npz")
        f0, amp, dist, G = (tf.constant(d[k]) for k in ("f0", "amp", "dist", "G"))
        ref = d["ref"].astype(np.float64)
        for ang in (False, True):
            def fwd(a, b, c):
                return core.harmonic_synthesis(frequencies=a, amplitudes=b, harmonic_distribution=c, n_samples=T,
                                               sample_rate=SR, amp_resample_method="window", use_angular_cumsum=ang)

            def step(a, b, c):
                with tf.GradientTape() as tape:
                    tape.watch([a, b, c])
                    loss = tf.reduce_sum(fwd(a, b, c) * G)
                return tape.gradient(loss, [a, b, c])
            for mode in ("eager", "tf_function", "xla"):
                wrap = {"eager": lambda f: f, "tf_function": lambda f: tf.function(f),
                        "xla": lambda f: tf.function(f, jit_compile=True)}[mode]
                for kind, f in (("forward", wrap(fwd)), ("train_step", wrap(step))):
                    name = f"tf_{mode}{'_angular' if ang else ''}"
                    try:
                        fn = lambda: f(f0, amp, dist)
                        t0 = time.time(); out = fn(); sync(out); first_s = time.time() - t0      # includes tracing / JIT
                        for _ in range(5): sync(fn())
                        tf.config.experimental.reset_memory_stats("GPU:0")
                        base = tf.config.experimental.get_memory_info("GPU:0")["current"]
                        calls = []
                        for _ in range(30):
                            t0 = time.perf_counter(); sync(fn()); calls.append((time.perf_counter() - t0) * 1000)
                        peak = (tf.config.experimental.get_memory_info("GPU:0")["peak"] - base) / 2**20
                        n = 50; t0 = time.perf_counter()
                        for _ in range(n): y = fn()
                        sync(y); ms_loop = (time.perf_counter() - t0) * 1000 / n
                        ms_call = statistics.median(calls)
                        emj = energy_mj(fn, ms_loop)
                        r = dict(impl=name, kind=kind, B=B, K=K, T=T, ms_call=round(ms_call, 4), ms_loop=round(ms_loop, 4),
                                 peak_extra_MB=round(peak, 1), energy_mJ=round(emj, 3), first_call_s=round(first_s, 2))
                        if kind == "forward":
                            o = out.numpy().astype(np.float64)
                            r["max_abs_err_vs_fp64"] = f"{np.abs(o - ref).max():.3e}"
                            r["rel_l2_err"] = f"{np.linalg.norm(o - ref) / np.linalg.norm(ref):.3e}"
                        rows.append(r); print(r); sys.stdout.flush()
                    except Exception as e:
                        print("FAILED", name, kind, B, K, T, "->", repr(e)[:300]); sys.stdout.flush()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    outp = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "tf_results.csv"
    with open(outp, "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", outp)


if __name__ == "__main__":
    {"gen": gen, "run": run}[sys.argv[1]]()
