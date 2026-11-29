"""Error over time: how far each implementation drifts from the fp64 reference along one 40 s clip (1,100,640000).
Per window of 0.25 s (4000 samples): error RMS relative to the reference RMS in that window, in dB (lower is better).
Implementations: faithful_eager (DDSP default path, fp32 cumsum), faithful_angular_compile (the compiled baseline), v1, v2.
Run:  python error_time.py 2>&1 | tee error_time_log.txt        (writes error_time_results.csv and figures/fig_error_time.png)"""
import csv, math
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ddsp_port import harmonic_synthesis, make_controls
from fused_ddsp import fused_harmonic_synthesis
from fused_v2 import fused_v2_synthesis
from bench_fused import angular, SR, HOP

B, K, T, WIN = 1, 100, 640000, 4000

if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    f0, amp, dist = make_controls(B, K, T // HOP, SR)
    with torch.no_grad():
        ref = harmonic_synthesis(f0.double(), amp.double(), dist.double(), T, SR, "window", False)[0]
        comp = torch.compile(angular, dynamic=False)
        outs = {"faithful_eager (DDSP default, fp32)": harmonic_synthesis(f0, amp, dist, T, SR, "window", False)[0],
                "faithful_angular_compile (fp32)": comp(f0, amp, dist, T)[0],
                "v1 (fp64 setup)": fused_harmonic_synthesis(f0, amp, dist, T, SR)[0],
                "v2 (integer phase)": fused_v2_synthesis(f0, amp, dist, T, SR)[0]}
    r = ref.view(-1, WIN)
    rms_ref = r.pow(2).mean(1).sqrt()
    rows, curves = [], {}
    for name, o in outs.items():
        e = (o.double() - ref).view(-1, WIN)
        db = 20 * torch.log10(e.pow(2).mean(1).sqrt() / rms_ref).cpu()
        curves[name] = db
        for i, v in enumerate(db.tolist()):
            rows.append(dict(impl=name.split(" ")[0], t_s=round((i + 0.5) * WIN / SR, 3), rel_err_db=round(v, 2)))
        print(f"{name:40s} first 1 s: {db[:4].mean():7.1f} dB   last 1 s: {db[-4:].mean():7.1f} dB   worst window: {db.max():7.1f} dB")
    with open("error_time_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    col = {"faithful_eager": "#eda100", "faithful_angular_compile": "#1baf7a", "v1": "#eb6834", "v2": "#2a78d6"}
    fig, ax = plt.subplots(figsize=(9, 4.4))
    t = [(i + 0.5) * WIN / SR for i in range(T // WIN)]
    for name, db in curves.items():
        ax.plot(t, db.tolist(), lw=1.8, color=col[name.split(" ")[0]], label=name)
    ax.axhline(0, color="#6b6b6b", lw=0.8, ls="--")
    ax.text(40, 1.5, "error as large as the signal", ha="right", va="bottom", fontsize=8, color="#6b6b6b")
    ax.set_xlabel("time in the clip (s)"); ax.set_ylabel("error relative to signal, dB (lower is better)")
    ax.set_title("Error vs fp64 reference along a 40 s clip, per 0.25 s window", fontsize=11)
    ax.grid(True, color="#e4e4e4"); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9, frameon=False, loc="center right")
    fig.savefig("figures/fig_error_time.png", dpi=150, bbox_inches="tight")
    print("wrote error_time_results.csv, figures/fig_error_time.png")
