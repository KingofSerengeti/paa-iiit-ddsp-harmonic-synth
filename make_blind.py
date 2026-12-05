"""Blind listening-test set (ABX). Question per trial: is X the same as A or as B?
Sources
  violin2 (demo/violin2/, from music_demo.py; controls learned by v2 on violin_sample_2):
    A1  resynth_v2 vs resynth_compile            ("nothing is lost": v2-trained vs torch.compile-trained resynthesis)
    B1  render_fp64_reference vs render_ddsp_default_fp32
    B2  render_fp64_reference vs render_v2
    P1  original vs resynth_v2                    (positive control: an audible difference)
  synthetic 40 s clip (the error_time.py controls: (1,100,640000) at 16 kHz), rendered here by the fp64 reference,
  DDSP's default fp32 path and v2; 6 s excerpts:
    C1  last 6 s:  fp64 vs default fp32          (largest phase drift, see figures/fig_error_time.png)
    C2  last 6 s:  fp64 vs v2
    C3  first 2 s: fp64 vs default fp32          (less drift: the error is still well below the signal)
Processing: mono 16 kHz, both items of a trial RMS-matched to -20 dBFS (same timbre, so RMS is an adequate loudness match),
20 ms fades, same length. Files are 32-bit float WAV. Note: the violin2 renders read here were written by music_demo.py as
16-bit WAV, so for B2 the measured difference is the 16-bit quantisation (about 100 dB below the signal), not v2's error. Per trial: A, B, X files and one presentation file (A, 1 s gap, B, 1 s gap, X, with 0.4 s tones
before A and B marking the order: 1 beep = A, 2 beeps = B, 3 beeps = X). Which item is A, and whether X = A or B, is drawn
at random (seed fixed, so the set is reproducible). The key, with the objective SNR between the two items, is written to
demo/blind/KEY_do_not_open_before_listening.csv; the order of trials to demo/blind/trials.csv (no answers).
Run:  python make_blind.py        (needs a GPU for the 40 s renders, ~5 GB)"""
import csv, math, os, random
import numpy as np
import soundfile as sf
import torch
from ddsp_port import harmonic_synthesis, make_controls
from fused_v2 import fused_v2_synthesis

SR, HOP, OUT = 16000, 64, os.path.join("demo", "blind")
V2DIR = os.path.join("demo", "violin2")


def rd(name):
    y, sr = sf.read(os.path.join(V2DIR, name + ".wav"))
    assert sr == SR, (name, sr)
    return y.astype(np.float64)


def synth_renders():
    B, K, T = 1, 100, 640000
    f0, amp, dist = make_controls(B, K, T // HOP, SR)          # identical to error_time.py
    with torch.no_grad():
        ref = harmonic_synthesis(f0.double(), amp.double(), dist.double(), T, SR, "window", False)[0]
        dflt = harmonic_synthesis(f0, amp, dist, T, SR, "window", False)[0].double()
        v2 = fused_v2_synthesis(f0, amp, dist, T, SR)[0].double()
    return {k: v.cpu().numpy() for k, v in (("fp64", ref), ("default_fp32", dflt), ("v2", v2))}


def match(y):
    y = y - y.mean()
    y = y * (10 ** (-20 / 20) / math.sqrt(np.mean(y ** 2)))
    n = int(0.02 * SR); r = np.linspace(0, 1, n)
    y[:n] *= r; y[-n:] *= r[::-1]
    return y


def beeps(k):
    t = np.arange(int(0.12 * SR)) / SR
    b = 0.15 * np.sin(2 * np.pi * 1000 * t) * np.hanning(len(t))
    g = np.zeros(int(0.08 * SR))
    return np.concatenate([np.concatenate([b, g]) for _ in range(k)] + [np.zeros(int(0.3 * SR))])


def snr_db(a, b):
    return 20 * math.log10(np.linalg.norm(a) / max(np.linalg.norm(a - b), 1e-300))


def main():
    os.makedirs(OUT, exist_ok=True)
    s = synth_renders()
    six = 6 * SR
    trials = [
        ("A1", "violin2: v2-trained vs compile-trained resynthesis", "resynth_v2", rd("resynth_v2"), "resynth_compile", rd("resynth_compile")),
        ("B1", "violin2: fp64 reference vs DDSP default fp32 render", "fp64_reference", rd("render_fp64_reference"), "ddsp_default_fp32", rd("render_ddsp_default_fp32")),
        ("B2", "violin2: fp64 reference vs v2 render", "fp64_reference", rd("render_fp64_reference"), "v2", rd("render_v2")),
        ("C1", "synthetic 40 s, last 6 s: fp64 vs DDSP default fp32", "fp64", s["fp64"][-six:], "default_fp32", s["default_fp32"][-six:]),
        ("C2", "synthetic 40 s, last 6 s: fp64 vs v2", "fp64", s["fp64"][-six:], "v2", s["v2"][-six:]),
        ("C3", "synthetic 40 s, first 2 s: fp64 vs DDSP default fp32 (less drift)", "fp64", s["fp64"][:2 * SR], "default_fp32", s["default_fp32"][:2 * SR]),
        ("P1", "violin2: original recording vs v2 resynthesis (positive control)", "original", rd("original"), "resynth_v2", rd("resynth_v2")),
    ]
    rng = random.Random(20261205)
    order = trials[:]; rng.shuffle(order)
    key, listing = [], []
    for i, (tid, desc, na, a, nb, b) in enumerate(order, 1):
        n = min(len(a), len(b)); a, b = a[:n], b[:n]
        snr = snr_db(a, b)                                   # before loudness matching (same gain scale)
        a, b = match(a), match(b)
        if rng.random() < 0.5:
            (na, a), (nb, b) = (nb, b), (na, a)
        x_is = rng.choice("AB")
        x = a if x_is == "A" else b
        name = f"trial{i:02d}"
        gap = np.zeros(SR)
        sf.write(os.path.join(OUT, f"{name}_A.wav"), a.astype(np.float32), SR, subtype="FLOAT")
        sf.write(os.path.join(OUT, f"{name}_B.wav"), b.astype(np.float32), SR, subtype="FLOAT")
        sf.write(os.path.join(OUT, f"{name}_X.wav"), x.astype(np.float32), SR, subtype="FLOAT")
        pres = np.concatenate([beeps(1), a, gap, beeps(2), b, gap, beeps(3), x])
        sf.write(os.path.join(OUT, f"{name}_presentation.wav"), pres.astype(np.float32), SR, subtype="FLOAT")
        key.append(dict(trial=name, id=tid, description=desc, A=na, B=nb, X_is=x_is, seconds=round(n / SR, 2),
                        snr_between_items_db=round(snr, 1)))
        listing.append(dict(trial=name, seconds=round(n / SR, 2), your_answer_X_is_A_or_B="", confidence_1to3=""))
        print(name, tid, f"{n / SR:.1f} s", f"SNR {snr:.1f} dB")
    for fn, rows in (("KEY_do_not_open_before_listening.csv", key), ("trials.csv", listing)):
        with open(os.path.join(OUT, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
