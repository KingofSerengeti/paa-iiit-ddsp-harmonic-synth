"""Gradient test for the v2 backward pass (fused_v2_grad.py).
Reference: autograd through ddsp_port.harmonic_synthesis in fp64. Loss L = sum(y * G) with a fixed random G, so the gradients
are vector-Jacobian products dL/df0, dL/damp, dL/ddist. (torch.autograd.gradcheck needs fp64 inputs; the kernel is fp32, so
the fp64 port's autograd is used as the reference instead.)
Pass criterion (chosen before running): for each input, rel_l2 < 1e-5 and max_abs < 1e-5 * max|reference gradient|.
v2 and v2 fast-sin use backward version 2 (default); v2 bwd1 is the first version.
Also reported: the fp32 port with angular cumsum (the compiled baseline's maths) under the same criterion.
Run:  python test_grad_v2.py 2>&1 | tee test_grad_v2_log.txt"""
import torch
from ddsp_port import harmonic_synthesis, make_controls
from fused_v2_grad import fused_v2_synthesis_grad
from test_v2 import controls_from_f0

TOL = 1e-5


def grads(fn, f0, amp, dist, G, dtype):
    x = [t.detach().to(dtype).requires_grad_(True) for t in (f0, amp, dist)]
    y = fn(*x)
    (y.to(torch.float64) * G).sum().backward()
    return [t.grad.double() for t in x]


def ref_grads(f0, amp, dist, T, sr, G):
    out = [[], [], []]
    for i in range(f0.shape[0]):                                       # per item, to bound fp64 memory
        g = grads(lambda a, b, c: harmonic_synthesis(a, b, c, T, sr, "window", False),
                  f0[i:i+1], amp[i:i+1], dist[i:i+1], G[i:i+1], torch.float64)
        for o, gi in zip(out, g): o.append(gi)
        torch.cuda.empty_cache()
    return [torch.cat(o) for o in out]


IMPLS = {
    "v2": lambda T, sr: (lambda a, b, c: fused_v2_synthesis_grad(a, b, c, T, sr)),
    "v2 fast-sin": lambda T, sr: (lambda a, b, c: fused_v2_synthesis_grad(a, b, c, T, sr, fast_sin=True)),
    "v2 bwd1": lambda T, sr: (lambda a, b, c: fused_v2_synthesis_grad(a, b, c, T, sr, bwd=1)),
    "angular fp32": lambda T, sr: (lambda a, b, c: harmonic_synthesis(a, b, c, T, sr, "window", True)),
}
summary = {n: [] for n in IMPLS}


def check(label, f0, amp, dist, T, sr):
    g = torch.Generator(device="cpu").manual_seed(7)
    G = torch.randn(f0.shape[0], T, generator=g, dtype=torch.float64).cuda()
    ref = ref_grads(f0, amp, dist, T, sr, G)
    for name, mk in IMPLS.items():
        got = grads(mk(T, sr), f0, amp, dist, G, torch.float32)
        oks, parts = [], []
        for nm, r, o in zip(("f0", "amp", "dist"), ref, got):
            rel = ((o - r).norm() / r.norm()).item() if r.norm() > 0 else 0.0
            mx = ((o - r).abs().max() / r.abs().max()).item() if r.abs().max() > 0 else 0.0
            ok = rel < TOL and mx < TOL
            oks.append(ok); parts.append(f"{nm}: rel_l2={rel:.2e} max/max={mx:.2e}")
        summary[name].append((label, all(oks)))
        print(f"  {label:34s} {name:13s} " + " | ".join(parts) + ("  PASS" if all(oks) else "  FAIL"))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    for B, K, T in [(2, 100, 1024), (2, 100, 16000), (1, 128, 64000), (4, 100, 64000)]:
        check(f"make_controls {(B, K, T)}", *make_controls(B, K, T // 64, 16000), T, 16000)
    m = torch.arange(10, 41, 3, dtype=torch.float32)
    check("f0 = 8000/m (11 items)", *controls_from_f0((8000.0 / m)[:, None, None].expand(-1, 250, 1).contiguous(), 100, 16000),
          16000, 16000)
    for f in (20.0, 3999.0, 9000.0):
        check(f"constant f0 = {f} Hz", *controls_from_f0(torch.full((1, 250, 1), f), 100, 16000), 16000, 16000)
    gg = torch.Generator().manual_seed(2)
    check("random jumps (2 items)", *controls_from_f0(50 + 1950 * torch.rand(2, 1000, 1, generator=gg), 100, 16000), 64000, 16000)
    check("hop 160, T 64000", *make_controls(2, 100, 400, 16000), 64000, 16000)
    check("sr 44100, hop 441", *make_controls(1, 100, 100, 44100), 44100, 44100)
    print("--- summary")
    for n, r in summary.items():
        fails = [l for l, ok in r if not ok]
        print(f"  {n:13s} {len(r) - len(fails)}/{len(r)} passed" + (f"; failed: {fails}" if fails else ""))
