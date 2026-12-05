"""End-to-end DDSP training step: how much of a real training step is the harmonic synthesizer?
Model (DDSP autoencoder decoder, ddsp/training/decoders.py RnnFcDecoder, without the z encoder):
  inputs per frame: f0_scaled = midi(f0)/127, loudness_scaled = (loudness_dB + 80)/80 (frame RMS in dB)
  each input -> fc stack (3 x [Dense 512, LayerNorm, LeakyReLU]); concat -> GRU 512 -> concat with inputs -> fc stack -> Dense(1+K)
  amp = exp_sigmoid(out[...,0]), dist = exp_sigmoid(out[...,1:]) with harmonics >= Nyquist removed, then normalised
  (DDSP synths.Harmonic.get_controls). No filtered-noise branch (it does not use the harmonic synthesizer).
Loss: DDSP multi-scale spectral loss, FFT sizes 2048..64, L1 on magnitude and log magnitude.
Step: forward (decoder, synth, loss), backward, Adam update.
Target audio: smooth instrument-like controls (ddsp_port.make_controls) rendered by v2 (SNR 131 dB vs fp64; v2_summary.csv).
Variants (only the synthesizer and the compilation scope change):
  eager_default      DDSP port, default fp32 cumsum phase, everything eager          (a direct port of DDSP)
  eager_angular      DDSP port, angular cumsum, everything eager
  compile_synth      synthesizer torch.compile'd (angular), decoder and loss eager
  compile_all        decoder + synthesizer (angular) + loss in one torch.compile region
  v2                 fused v2 kernel with its backward pass, decoder and loss eager
  v2_compile_rest    v2 synthesizer; decoder and loss each torch.compile'd
  nosynth            decoder and loss only: synthesizer replaced by a negligible differentiable op (the floor)
  nosynth_compile_rest  the same, with decoder and loss compiled
synth share of a step = (step - matching nosynth step) / step (compile_all and v2_compile_rest use nosynth_compile_rest).
Timing: 10 warm-up steps (compilation excluded), then 30 steps timed with CUDA events, sync once at the end; the median
of 3 such blocks is reported. Peak memory = max allocated during the timed steps minus the memory before them
(parameters, optimiser state, inputs). Out-of-memory is recorded as such.
Run:  python e2e_bench.py 2>&1 | tee e2e_log.txt         (writes e2e_results.csv; --out FILE, --quick for a smoke test,
      --small for a 4-config subset used on other GPUs)"""
import csv, math, statistics, sys, time
import torch
import torch.nn as nn
import torch._dynamo
torch._dynamo.config.cache_size_limit = 64
from ddsp_port import harmonic_synthesis, make_controls
from fused_v2 import fused_v2_synthesis
from fused_v2_grad import fused_v2_synthesis_grad

FFTS = (2048, 1024, 512, 256, 128, 64)
HOPS = {16000: 64, 44100: 175, 48000: 192}      # ~250 frames per second (DDSP uses 250 at 16 kHz)
VARIANTS = ("eager_default", "eager_angular", "compile_synth", "compile_all", "v2", "v2_compile_rest",
            "nosynth", "nosynth_compile_rest")


def exp_sigmoid(x):                              # ddsp.core.exp_sigmoid
    return 2.0 * torch.sigmoid(x) ** math.log(10.0) + 1e-7


def fc_stack(i, h=512, n=3):
    layers = []
    for _ in range(n):
        layers += [nn.Linear(i, h), nn.LayerNorm(h), nn.LeakyReLU()]
        i = h
    return nn.Sequential(*layers)


class Decoder(nn.Module):
    def __init__(self, K, h=512):
        super().__init__()
        self.f_in, self.l_in = fc_stack(1, h), fc_stack(1, h)
        self.gru = nn.GRU(2 * h, h, batch_first=True)
        self.out_stack = fc_stack(h + 2, h)
        self.dense = nn.Linear(h, 1 + K)

    def forward(self, f0, ld, sr):
        f0s = (12 * torch.log2(f0 / 440.0) + 69) / 127.0
        x = torch.cat([self.f_in(f0s), self.l_in(ld)], -1)
        x, _ = self.gru(x)
        x = self.dense(self.out_stack(torch.cat([x, f0s, ld], -1)))
        amp = exp_sigmoid(x[..., :1])
        K = x.shape[-1] - 1
        k = torch.arange(1, K + 1, device=f0.device, dtype=f0.dtype)
        dist = exp_sigmoid(x[..., 1:]) * (f0 * k < sr / 2).to(x.dtype)
        dist = dist / dist.sum(-1, keepdim=True).clamp_min(1e-7)
        return amp, dist


def spectral_loss(y, t):
    loss = 0.0
    for n in FFTS:
        w = torch.hann_window(n, device=y.device)
        Y = torch.stft(y, n, n // 4, window=w, return_complex=True).abs()
        Tt = torch.stft(t, n, n // 4, window=w, return_complex=True).abs()
        loss = loss + (Y - Tt).abs().mean() + (torch.log(Y + 1e-7) - torch.log(Tt + 1e-7)).abs().mean()
    return loss


def make_batch(B, K, secs, sr):
    hop = HOPS[sr]
    T = int(round(secs * sr)) // hop * hop
    F = T // hop
    f0, amp, dist = make_controls(B, K, F, sr)
    with torch.no_grad():
        target = fused_v2_synthesis(f0, amp, dist, T, sr)
    target = target / target.abs().amax(-1, keepdim=True) * 0.9
    rms = target.reshape(B, F, hop).pow(2).mean(-1, keepdim=True).sqrt()
    ld = ((20 * torch.log10(rms + 1e-5)).clamp_min(-80) + 80) / 80
    return f0, ld, target, T


def build(variant, model, sr, T):
    if variant.startswith("v2"):
        synth = lambda f0, a, d: fused_v2_synthesis_grad(f0, a, d, T, sr)
    elif variant.startswith("nosynth"):
        hop = T // model.last_F
        synth = lambda f0, a, d: (a[..., 0] * d[..., 0]).repeat_interleave(hop, 1)
    elif variant == "eager_default":
        synth = lambda f0, a, d: harmonic_synthesis(f0, a, d, T, sr, "window", False)
    elif variant == "eager_angular":
        synth = lambda f0, a, d: harmonic_synthesis(f0, a, d, T, sr, "window", True)
    elif variant == "compile_synth":
        synth = torch.compile(lambda f0, a, d: harmonic_synthesis(f0, a, d, T, sr, "window", True), dynamic=False)
    elif variant == "compile_all":
        def full(f0, ld, tgt):
            a, d = model(f0, ld, sr)
            return spectral_loss(harmonic_synthesis(f0, a, d, T, sr, "window", True), tgt)
        return torch.compile(full, dynamic=False)
    if variant.endswith("compile_rest"):
        dec = torch.compile(lambda f0, ld: model(f0, ld, sr), dynamic=False)
        loss_fn = torch.compile(spectral_loss, dynamic=False)
    else:
        dec, loss_fn = (lambda f0, ld: model(f0, ld, sr)), spectral_loss
    def full(f0, ld, tgt):
        a, d = dec(f0, ld)
        return loss_fn(synth(f0, a, d), tgt)
    return full


def run_variant(variant, B, K, secs, sr, blocks=3, n=30):
    torch._dynamo.reset(); torch.cuda.empty_cache()
    torch.manual_seed(0)
    f0, ld, target, T = make_batch(B, K, secs, sr)
    model = Decoder(K).cuda(); model.last_F = f0.shape[1]
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    fn = build(variant, model, sr, T)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = fn(f0, ld, target)
        loss.backward(); opt.step()
        return loss
    t0 = time.time()
    first_loss = step().item()
    for _ in range(9):
        step()
    torch.cuda.synchronize(); warm_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    times = []
    for _ in range(blocks):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n):
            loss = step()
        e.record(); e.synchronize()
        times.append(s.elapsed_time(e) / n)
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    return dict(ms_step=round(statistics.median(times), 3), ms_step_min=round(min(times), 3),
                peak_extra_MB=round(peak, 1), first_loss=round(first_loss, 4), loss_after=round(loss.item(), 4),
                warmup_s=round(warm_s, 1), T=T, F=f0.shape[1])


def configs(quick, small=False):
    if quick:
        return [(2, 100, 1.0, 16000)]
    if small:                                     # short subset for other GPUs (Colab)
        return [(16, 100, 4.0, 16000), (16, 100, 4.0, 48000), (1, 100, 4.0, 16000), (16, 100, 16.0, 16000)]
    base = (16, 100, 4.0, 16000)                  # DDSP solo-instrument setting: 4 s at 16 kHz (batch 32 in DDSP)
    out = [base]
    for sr in (44100, 48000):                     out.append((16, 100, 4.0, sr))
    for secs in (1.0, 2.0, 8.0, 16.0):            out.append((16, 100, secs, 16000))
    for K in (20, 60):                            out.append((16, K, 4.0, 16000))
    for B in (1, 4, 32):                          out.append((B, 100, 4.0, 16000))
    out += [(32, 100, 4.0, 48000), (4, 100, 16.0, 48000)]
    return out


def main():
    quick = "--quick" in sys.argv
    outp = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else ("e2e_quick.csv" if quick else "e2e_results.csv")
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__); sys.stdout.flush()
    rows = []
    for B, K, secs, sr in configs(quick, "--small" in sys.argv):
        res = {}
        for v in VARIANTS:
            r = dict(variant=v, B=B, K=K, secs=secs, sr=sr)
            try:
                r.update(run_variant(v, B, K, secs, sr, *( (1, 5) if quick else (3, 30))))
            except torch.cuda.OutOfMemoryError:
                r["status"] = "OOM"
            except Exception as e:
                r["status"] = "FAILED " + repr(e)[:200]
            res[v] = r
            torch.cuda.empty_cache()
        for v, r in res.items():
            floor = res["nosynth_compile_rest" if v in ("v2_compile_rest", "compile_all") else "nosynth"]
            if "ms_step" in r and "ms_step" in floor and not v.startswith("nosynth"):
                r["synth_share_pct"] = round(100 * (r["ms_step"] - floor["ms_step"]) / r["ms_step"], 1)
            r.setdefault("status", "ok")
            rows.append(r); print(r); sys.stdout.flush()
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(outp, "w", newline="") as f:      # rewritten after every config, so a crash keeps earlier rows
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print("wrote", outp)


if __name__ == "__main__":
    main()
