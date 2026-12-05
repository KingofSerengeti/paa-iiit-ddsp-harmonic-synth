"""Where does the end-to-end training step's time go? torch.profiler over 10 steps of e2e_bench.py's model at the base config
(B=16, K=100, 4 s, 16 kHz), for the v2, compile_synth, eager_default and nosynth variants.
The step is split into regions with record_function ("decoder", "synth", "loss", "backward", "optimizer"); the GPU time of the
kernels launched inside each region is summed per step. Backward kernels run on autograd's own thread and are not linked to
a region, so "backward" = all kernels minus the other regions (backward of decoder, synthesizer and loss together).
The eight longest kernels of each variant are listed in the log.
Run:  python e2e_breakdown.py 2>&1 | tee e2e_breakdown_log.txt       (writes e2e_breakdown.csv)"""
import csv, sys
import torch
from torch.profiler import profile, ProfilerActivity, record_function
import torch._dynamo
from e2e_bench import Decoder, make_batch, spectral_loss, build
from ddsp_port import harmonic_synthesis
from fused_v2_grad import fused_v2_synthesis_grad

B, K, SECS, SR = 16, 100, 4.0, 16000
REGIONS = ("decoder", "synth", "loss", "backward", "optimizer")


def synth_fn(variant, T):
    if variant == "v2":
        return lambda f0, a, d: fused_v2_synthesis_grad(f0, a, d, T, SR)
    if variant == "compile_synth":
        return torch.compile(lambda f0, a, d: harmonic_synthesis(f0, a, d, T, SR, "window", True), dynamic=False)
    if variant == "eager_default":
        return lambda f0, a, d: harmonic_synthesis(f0, a, d, T, SR, "window", False)
    hop = T // F_
    return lambda f0, a, d: (a[..., 0] * d[..., 0]).repeat_interleave(hop, 1)


def main():
    global F_
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    rows = []
    for variant in ("v2", "compile_synth", "eager_default", "nosynth"):
        torch._dynamo.reset(); torch.cuda.empty_cache(); torch.manual_seed(0)
        f0, ld, target, T = make_batch(B, K, SECS, SR); F_ = f0.shape[1]
        model = Decoder(K).cuda(); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        synth = synth_fn(variant, T)

        def step():
            opt.zero_grad(set_to_none=True)
            with record_function("decoder"):
                a, d = model(f0, ld, SR)
            with record_function("synth"):
                y = synth(f0, a, d)
            with record_function("loss"):
                loss = spectral_loss(y, target)
            with record_function("backward"):
                loss.backward()
            with record_function("optimizer"):
                opt.step()
        for _ in range(10):
            step()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                step()
            torch.cuda.synchronize()
        # GPU time per region: each region's record_function event carries the device time of the kernels it launched
        tot = {r: 0.0 for r in REGIONS}
        for ev in prof.key_averages():
            if ev.key in REGIONS:
                tot[ev.key] = ev.device_time_total / 1000 / 10        # ms per step
        cuda_ev = [e for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA and e.key not in REGIONS]
        all_gpu = sum(e.device_time_total for e in cuda_ev) / 1000 / 10        # kernels only (region annotations excluded)
        # backward kernels run on autograd's thread and are not linked to the "backward" region: take them as the remainder
        tot["backward"] = all_gpu - sum(tot[r] for r in REGIONS if r != "backward")
        # the biggest kernels overall, for the reading
        kern = sorted(cuda_ev,
                      key=lambda e: -e.device_time_total)[:8]
        print(f"\n== {variant}: GPU ms per step by region: " + ", ".join(f"{r} {tot[r]:.2f}" for r in REGIONS)
              + f" | all kernels {all_gpu:.2f}")
        for e in kern:
            print(f"   {e.device_time_total / 1000 / 10:8.3f} ms  {e.key[:90]}")
        for r in REGIONS:
            rows.append(dict(variant=variant, region=r, gpu_ms_per_step=round(tot[r], 3)))
        rows.append(dict(variant=variant, region="all_kernels", gpu_ms_per_step=round(all_gpu, 3)))
        sys.stdout.flush()
    with open("e2e_breakdown.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("wrote e2e_breakdown.csv")


if __name__ == "__main__":
    main()
