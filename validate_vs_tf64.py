"""
Second validation step against the original TensorFlow DDSP core.py (ddsp/ddsp/core.py, CPU only).
validate_vs_tf.py compares fp32 outputs, which differ by rounding. This script removes rounding from the comparison:
core.py is loaded with every tf.float32 replaced by tf.float64, so the original code runs in fp64 and can be compared
with ddsp_port.py in fp64. It also feeds the port TF's own frequency envelope (tf.image.resize returns fp32), and compares the two cumsum implementations alone (tf.cumsum vs torch.cumsum, fp32) to
locate the source of the fp32 gap seen in validate_vs_tf.py.

  1) torch env :  python validate_vs_tf.py gen                       (inputs and port outputs, as before)
  2) tf env    :  python validate_vs_tf64.py tf ddsp/ddsp/core.py   -> writes val_tf64.npz
  3) torch env :  python validate_vs_tf64.py compare 2>&1 | tee validate_tf_log.txt
"""
import sys, types
import numpy as np

B, K, T, SR, HOP = 2, 100, 16000, 16000, 64


def tf_run(core_path):
    import os; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf
    src = open(core_path).read().replace("tf.float32", "tf.float64").replace("tf.linspace(", "_lin64(")
    src = src.replace("tf.signal.hann_window(window_length)", "tf.signal.hann_window(window_length, dtype=tf.float64)")
    core = types.ModuleType("ddsp_core64")
    core._lin64 = lambda *a, **k: tf.cast(tf.linspace(*a, **k), tf.float64)   # tf.linspace on Python floats gives fp32
    exec(compile(src, core_path, "exec"), core.__dict__)
    d = np.load("val_inputs.npz"); out = {}
    for ang in (False, True):
        a = core.harmonic_synthesis(frequencies=d["f0"].astype(np.float64), amplitudes=d["amp"].astype(np.float64),
                                    harmonic_distribution=d["dist"].astype(np.float64), n_samples=T, sample_rate=SR,
                                    amp_resample_method="window", use_angular_cumsum=ang)
        out[f"tf64_ang{int(ang)}"] = np.asarray(a)
    # tf.compat.v1.image.resize returns fp32 even for fp64 input; keep TF's frequency envelope to separate this step
    env = core.resample(d["f0"].astype(np.float64) * np.arange(1, K + 1, dtype=np.float64), T)
    out["tf_freq_env"] = np.asarray(env); out["tf_freq_env_dtype"] = np.array(str(env.dtype))
    # cumsum alone: per-sample angular frequency of every harmonic, as oscillator_bank builds it
    f0 = np.repeat(d["f0"][:, :, 0], HOP, axis=1)[:, :T].astype(np.float32)            # [B,T] (step upsampling)
    omega = (2 * np.pi * f0[:, :, None] * np.arange(1, K + 1, dtype=np.float32) / SR).astype(np.float32)
    out["omega"] = omega
    out["tf_cumsum32"] = tf.cumsum(tf.constant(omega), axis=1).numpy()
    np.savez("val_tf64.npz", **out); print("wrote val_tf64.npz")


def compare():
    import torch
    p, t32, t64 = np.load("val_port.npz"), np.load("val_tf.npz"), np.load("val_tf64.npz")

    def stats(a, b):
        a, b = a.astype(np.float64), b.astype(np.float64)
        return f"max_abs={np.abs(a - b).max():.3e}  rel_L2={np.linalg.norm(a - b) / np.linalg.norm(b):.3e}"
    ref = p["port64"]
    print("Full harmonic_synthesis, (B,K,T) = (2,100,16000), make_controls inputs")
    for ang in (0, 1):
        print(f"angular_cumsum={bool(ang)}")
        print("  TF fp64   vs port fp64 :", stats(t64[f"tf64_ang{ang}"], ref))
        print("  TF fp32   vs port fp64 :", stats(t32[f"tf_ang{ang}"], ref))
        print("  port fp32 vs port fp64 :", stats(p[f"port32_ang{ang}"], ref))
    from ddsp_port import upsample_with_windows, oscillator_bank
    print("\nTF frequency-envelope dtype for fp64 input:", t64["tf_freq_env_dtype"])
    d = np.load("val_inputs.npz")
    amp_env = upsample_with_windows(torch.from_numpy(d["amp"]).double() * torch.from_numpy(d["dist"]).double(), T)
    for ang in (0, 1):
        o = oscillator_bank(torch.from_numpy(t64["tf_freq_env"]).double(), amp_env, SR, bool(ang)).numpy()
        print(f"  angular_cumsum={bool(ang)}: TF fp64 vs port fp64 fed TF's frequency envelope :",
              stats(t64[f"tf64_ang{ang}"], o))
    om = t64["omega"]
    c64 = np.cumsum(om.astype(np.float64), axis=1)
    ct = torch.cumsum(torch.from_numpy(om), dim=1).numpy()
    print("\ncumsum alone (phase in radians, fp32 input), vs fp64 cumsum of the same input")
    print("  tf.cumsum    fp32 (CPU) :", stats(t64["tf_cumsum32"], c64))
    print("  torch.cumsum fp32 (CPU) :", stats(ct, c64))
    ctg = torch.cumsum(torch.from_numpy(om).cuda(), dim=1).cpu().numpy()
    print("  torch.cumsum fp32 (GPU) :", stats(ctg, c64))
    print("  max |phase| (rad)       :", f"{np.abs(c64).max():.1f}")


if __name__ == "__main__":
    {"tf": lambda: tf_run(sys.argv[2]), "compare": compare}[sys.argv[1]]()
