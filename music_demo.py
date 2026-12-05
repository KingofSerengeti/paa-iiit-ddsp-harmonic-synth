"""Resynthesis of a real recording with the differentiable harmonic synthesizer (analysis by synthesis).
1. Load a mono recording at 16 kHz (at most --max_s seconds), length cut to a multiple of the hop (64).
2. Pitch per frame with pYIN (librosa); unvoiced frames take the nearest voiced pitch (their loudness is learned, so it can go to 0).
3. Learn amplitude [1,F,1] and harmonic distribution [1,F,K] per frame by gradient descent (Adam, learning rate 0.05 -> 0.002, cosine) on DDSP's multi-scale
   spectral loss (FFT sizes 2048..64, L1 on magnitude and log magnitude). Pitch is kept fixed, as in DDSP's autoencoder.
   amp = exp_sigmoid(x) and dist = softmax over harmonics below Nyquist (DDSP's scaling and normalisation).
4. The same optimisation is run with each synthesizer backend (v2 with its backward pass; torch.compile of the fp32 port),
   from the same initial values. Reported per backend: time per iteration, synthesizer-only time per step (forward + backward),
   peak memory, final loss.
5. Writes to demo/<name>/: original.wav, resynth_<backend>.wav, and for the listening test the learned controls rendered by
   the fp64 reference, by DDSP's default fp32 path and by v2, plus their differences from the fp64 render (amplified 1000x,
   gain stated in the file name); spectrograms.png; demo_results.csv rows.
Run:  python music_demo.py <audio file> [--name NAME] [--iters 1500] [--max_s 30] [--k 100] [--fmin 50] [--fmax 2000]
(--fmin/--fmax restrict the pitch search, e.g. to follow a melody above a drone.)"""
import argparse, csv, math, os, sys, time
import numpy as np
import torch
import soundfile as sf
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ddsp_port import harmonic_synthesis
from fused_v2 import fused_v2_synthesis
from fused_v2_grad import fused_v2_synthesis_grad

SR, HOP = 16000, 64
FFTS = (2048, 1024, 512, 256, 128, 64)


def exp_sigmoid(x):                                     # DDSP core.exp_sigmoid (exponent 10, max 2, threshold 1e-7)
    return 2.0 * torch.sigmoid(x) ** math.log(10.0) + 1e-7


def spectral_loss(y, t):
    loss = 0.0
    for n in FFTS:
        w = torch.hann_window(n, device=y.device)
        Y = torch.stft(y, n, n // 4, window=w, return_complex=True).abs()
        Tt = torch.stft(t, n, n // 4, window=w, return_complex=True).abs()
        loss = loss + (Y - Tt).abs().mean() + (torch.log(Y + 1e-7) - torch.log(Tt + 1e-7)).abs().mean()
    return loss


def load(path, max_s):
    y, sr = sf.read(path, always_2d=True)
    y = y.mean(1).astype(np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y = y[: int(max_s * SR)]
    y = y[: (len(y) // HOP) * HOP]
    return y / (np.abs(y).max() + 1e-9) * 0.9


def pitch(y, F, fmin=50.0, fmax=2000.0):
    f0, voiced, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=SR, frame_length=2048, hop_length=HOP)
    f0 = f0[:F]; voiced = voiced[:F]
    idx = np.where(np.isfinite(f0))[0]
    if len(idx) == 0:
        raise SystemExit("pYIN found no pitched frames")
    f0 = np.interp(np.arange(F), idx, f0[idx])          # fill unvoiced frames from the nearest voiced pitch
    return f0.astype(np.float32), voiced


def controls(p_amp, p_dist, f0, K):
    k = torch.arange(1, K + 1, device=f0.device)
    mask = f0 * k >= SR / 2                              # [1,F,K]
    dist = torch.softmax(p_dist.masked_fill(mask, -1e9), -1).masked_fill(mask, 0.0)
    return exp_sigmoid(p_amp), dist


def fit(backend, target, f0, K, iters, seed=0):
    torch.manual_seed(seed)
    F = f0.shape[1]
    p_amp = torch.full((1, F, 1), -2.0, device="cuda", requires_grad=True)
    p_dist = (0.01 * torch.randn(1, F, K, device="cuda")).requires_grad_(True)
    opt = torch.optim.Adam([p_amp, p_dist], lr=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.002)
    T = target.shape[-1]
    if backend == "v2":
        synth = lambda a, d: fused_v2_synthesis_grad(f0, a, d, T, SR)
    else:
        comp = torch.compile(lambda f, a, d: harmonic_synthesis(f, a, d, T, SR, "window", True), dynamic=False)
        synth = lambda a, d: comp(f0, a, d)
    losses = []
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    t0 = None
    for it in range(iters):
        if it == 10:                                     # exclude compilation / warm-up from the timing
            torch.cuda.synchronize(); t0 = time.time()
        opt.zero_grad(set_to_none=True)
        amp, dist = controls(p_amp, p_dist, f0, K)
        y = synth(amp, dist)
        loss = spectral_loss(y[0], target)
        loss.backward(); opt.step(); sched.step()
        losses.append(loss.item())
    torch.cuda.synchronize()
    ms_iter = (time.time() - t0) * 1000 / (iters - 10)
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    # synthesizer alone: forward + backward of the learned controls, CUDA events, median of 20
    amp, dist = [t.detach().requires_grad_(True) for t in controls(p_amp, p_dist, f0, K)]
    g = torch.randn(1, T, device="cuda")
    ts = []
    for i in range(25):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); y = synth(amp, dist); torch.autograd.grad((y * g).sum(), (amp, dist)); e.record(); e.synchronize()
        if i >= 5: ts.append(s.elapsed_time(e))
    with torch.no_grad():
        amp, dist = controls(p_amp, p_dist, f0, K)
    return dict(ms_iter=ms_iter, synth_ms=float(np.median(ts)), peak_MB=peak, final_loss=float(np.mean(losses[-20:])),
                first_loss=losses[0], losses=losses, amp=amp.detach(), dist=dist.detach())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio"); ap.add_argument("--name"); ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--max_s", type=float, default=30.0); ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--fmin", type=float, default=50.0); ap.add_argument("--fmax", type=float, default=2000.0)
    a = ap.parse_args()
    name = a.name or os.path.splitext(os.path.basename(a.audio))[0]
    out = os.path.join("demo", name); os.makedirs(out, exist_ok=True)
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| input", a.audio)
    y = load(a.audio, a.max_s); T = len(y); F = T // HOP
    f0_np, voiced = pitch(y, F, a.fmin, a.fmax)
    print(f"{T / SR:.2f} s, {F} frames, voiced frames {voiced.mean() * 100:.1f}%, median f0 {np.median(f0_np[voiced[:F]] if voiced.any() else f0_np):.1f} Hz")
    sf.write(os.path.join(out, "original.wav"), y, SR)
    target = torch.from_numpy(y).cuda()
    f0 = torch.from_numpy(f0_np).cuda()[None, :, None]
    res = {}
    for backend in ("v2", "compile"):
        torch._dynamo.reset(); torch.cuda.empty_cache()
        r = fit(backend, target, f0, a.k, a.iters)
        res[backend] = r
        print(f"{backend:8s} ms/iter {r['ms_iter']:.2f}  synth fwd+bwd {r['synth_ms']:.3f} ms  peak {r['peak_MB']:.1f} MB  "
              f"loss {r['first_loss']:.3f} -> {r['final_loss']:.3f}")
    # renders of the v2-learned controls for listening
    amp, dist = res["v2"]["amp"], res["v2"]["dist"]
    with torch.no_grad():
        ref = harmonic_synthesis(f0.double(), amp.double(), dist.double(), T, SR, "window", False)[0]
        rend = {"fp64_reference": ref,
                "ddsp_default_fp32": harmonic_synthesis(f0, amp, dist, T, SR, "window", False)[0].double(),
                "compile_angular_fp32": harmonic_synthesis(f0, amp, dist, T, SR, "window", True)[0].double(),
                "v2": fused_v2_synthesis(f0, amp, dist, T, SR)[0].double()}
        resyn_c = harmonic_synthesis(f0, res["compile"]["amp"], res["compile"]["dist"], T, SR, "window", True)[0]
    peak_ref = ref.abs().max().item()
    sf.write(os.path.join(out, "resynth_v2.wav"), (rend["v2"] / peak_ref * 0.9).float().cpu().numpy(), SR)
    sf.write(os.path.join(out, "resynth_compile.wav"), (resyn_c / resyn_c.abs().max() * 0.9).float().cpu().numpy(), SR)
    rows = []
    for k, v in rend.items():
        sf.write(os.path.join(out, f"render_{k}.wav"), (v / peak_ref * 0.9).float().cpu().numpy(), SR)
        if k != "fp64_reference":
            d = v - ref
            snr = 20 * math.log10(ref.norm().item() / max(d.norm().item(), 1e-300))
            sf.write(os.path.join(out, f"diff_{k}_x1000.wav"), (d / peak_ref * 0.9 * 1000).clamp(-1, 1).float().cpu().numpy(), SR)
            rows.append(dict(name=name, kind="render_snr_db", impl=k, value=round(snr, 1)))
            print(f"render {k:22s} SNR vs fp64 {snr:6.1f} dB")
    for b, r in res.items():
        for key in ("ms_iter", "synth_ms", "peak_MB", "first_loss", "final_loss"):
            rows.append(dict(name=name, kind=key, impl=b, value=round(r[key], 4)))
    rows.append(dict(name=name, kind="seconds", impl="", value=round(T / SR, 2)))
    rows.append(dict(name=name, kind="iters", impl="", value=a.iters))
    new = not os.path.exists("demo_results.csv")
    with open("demo_results.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        if new: w.writeheader()
        w.writerows(rows)
    # spectrograms: original vs v2 resynthesis, and the loss curves
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), gridspec_kw={"height_ratios": [1, 1, 0.6]})
    for axi, sig, title in [(ax[0], y, "original"), (ax[1], rend["v2"].float().cpu().numpy(), "resynthesis (v2, learned controls)")]:
        S = librosa.amplitude_to_db(np.abs(librosa.stft(sig, n_fft=1024, hop_length=256)), ref=np.max)
        librosa.display.specshow(S, sr=SR, hop_length=256, x_axis="time", y_axis="hz", ax=axi, vmin=-80, vmax=0, cmap="magma")
        axi.set_title(title, fontsize=10); axi.set_ylim(0, 8000)
    for b, col in (("v2", "#2a78d6"), ("compile", "#1baf7a")):
        ax[2].plot(res[b]["losses"], color=col, lw=1.2, label=f"{b} ({res[b]['ms_iter']:.1f} ms per iteration)")
    ax[2].set_xlabel("iteration"); ax[2].set_ylabel("spectral loss"); ax[2].set_yscale("log"); ax[2].legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "spectrograms.png"), dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    import librosa.display  # noqa: F401  (registers specshow)
    main()
