"""
fused_v2_grad.py - backward pass for the v2 kernel, as a torch.autograd.Function (forward = fused_v2.py unchanged).

Forward (sample t = j*hop + n, frame j, j1 = min(j+1, F-1), w = 0.5 - 0.5*cos(pi*n/hop)):
    y[t] = sum_{k <= kmax(t)} a_k(t) * sin(2*pi*k*phi(t)),   a_k(t) = g_j*d_{j,k}*(1-w) + g_{j1}*d_{j1,k}*w
    phi(t) = sum_{s <= t} f(s)/sr  (cycles),   f(s) = f0_i*(1-n_s/hop) + f0_{i1}*(n_s/hop)  for s in frame i
Gradients, with G(t) = dL/dy[t]:
  amp / dist:  C_{j,k} = sum_t G(t) * wt_j(t) * sin(2*pi*k*phi(t)) over k <= kmax(t), where wt_j(t) is the weight of frame j
               at sample t ((1-w) if t is in frame j, w if j is the j1 of t's frame; both at the last frame).
               dL/dd_{j,k} = g_j * C_{j,k},   dL/dg_j = sum_k d_{j,k} * C_{j,k}.
               Kernel: one block per (frame j, batch b), one thread per harmonic; the block's samples (frames j-1 and j)
               are staged in shared memory with their integer phase X(t), kmax(t) and G(t)*wt_j(t).
  f0:          Q(t) = G(t) * sum_{k <= kmax(t)} a_k(t) * 2*pi*k * cos(2*pi*k*phi(t))   (= G * dy/dphi, one thread per sample)
               R(s) = sum_{t >= s} Q(t)  (suffix sum, fp64),   dL/df0_i = (1/sr) * sum_s c_i(s) * R(s),
               c_i(s) = interpolation weight of frame i at sample s (same pattern as the amplitude weights, linear).
  The Nyquist mask (k <= kmax) is a step function of f0; its derivative is zero almost everywhere, as with torch.where
  in ddsp_port.py. The phase used in the backward pass is the same integer phase as in the forward pass (P = k*X mod 2^32).
"""
import torch
from torch.utils.cpp_extension import load_inline
import fused_v2

_SRC = fused_v2._CUDA.split("torch::Tensor fused_v2(")[0]          # same device functions and forward kernels as v2

_CPP = ("std::vector<torch::Tensor> v2_backward(torch::Tensor f0, torch::Tensor amp, torch::Tensor dist, torch::Tensor gout, "
        "int64_t T, double sr, bool fast_sin, bool need_f0);")

_CUDA = _SRC + r"""
#include <vector>

__device__ __forceinline__ uint32_t sample_X(const u64* __restrict__ tab, int b, int F, int hop, int t)
{
    const int j = t / hop, n = t - j * hop;
    const u64* e = tab + ((size_t)b * F + j) * 3;
    const u64 S = e[0] + (u64)(n + 1) * e[1] + e[2] * ((u64)n * (u64)(n + 1) / 2ull);
    return (uint32_t)(S >> 16);
}

template <bool FAST>
__device__ __forceinline__ float sin_of(uint32_t P)
{
    const float p = (float)(P >> 8) * 5.9604644775390625e-8f;
    if (FAST) { const float r = p - rintf(p); return __sinf(6.2831853071795864f * r); }
    return sinpif(2.f * p);
}
template <bool FAST>
__device__ __forceinline__ float cos_of(uint32_t P)
{
    const float p = (float)(P >> 8) * 5.9604644775390625e-8f;
    if (FAST) { const float r = p - rintf(p); return __cosf(6.2831853071795864f * r); }
    return cospif(2.f * p);
}

// dL/d dist and the per-frame terms of dL/d amp. grid (F, B), block >= 32 threads, dynamic shared memory 12 B per window sample.
template <bool FAST>
__global__ void bwd_amp_kernel(const float* __restrict__ f0, const float* __restrict__ amp, const float* __restrict__ dist,
                               const u64* __restrict__ tab, const float* __restrict__ gout, float* __restrict__ gdist,
                               float* __restrict__ gamp, int F, int K, int T, int hop, double nyq)
{
    extern __shared__ unsigned char smem[];
    const int j = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int t_lo = max(0, (j - 1) * hop), t_hi = min(T, (j + 1) * hop), W = t_hi - t_lo;
    uint32_t* sX = (uint32_t*)smem;
    int* sK = (int*)(sX + W);
    float* sC = (float*)(sK + W);
    const float* fb = f0 + (size_t)b * F;
    for (int i = tid; i < W; i += blockDim.x) {
        const int t = t_lo + i, jt = t / hop, n = t - jt * hop, j1t = min(jt + 1, F - 1);
        const float w = 0.5f - 0.5f * cospif((float)n / (float)hop);
        float wt = 0.f;
        if (jt == j) wt += 1.f - w;
        if (j1t == j) wt += w;
        sX[i] = sample_X(tab, b, F, hop, t);
        sK[i] = kmax_tiebreak(fb[jt], fb[j1t], K, T, F, t, nyq);
        sC[i] = gout[(size_t)b * T + t] * wt;
    }
    __syncthreads();
    const float g = amp[(size_t)b * F + j];
    float ga = 0.f;
    for (int k = tid + 1; k <= K; k += blockDim.x) {
        float C = 0.f;
        for (int i = 0; i < W; ++i)
            if (k <= sK[i]) C += sC[i] * sin_of<FAST>((uint32_t)k * sX[i]);
        gdist[((size_t)b * F + j) * K + (k - 1)] = g * C;
        ga += dist[((size_t)b * F + j) * K + (k - 1)] * C;
    }
    // block reduction of ga -> gamp[b, j]
    for (int o = 16; o > 0; o >>= 1) ga += __shfl_down_sync(0xffffffffu, ga, o);
    __shared__ float ws[32];
    if ((tid & 31) == 0) ws[tid >> 5] = ga;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (int)((blockDim.x + 31) / 32)) ? ws[tid] : 0.f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid == 0) gamp[(size_t)b * F + j] = v;
    }
}

// Q(t) = G(t) * dy/dphi(t) (phi in cycles). One thread per sample, same structure as v2_kernel.
template <bool FAST>
__global__ void bwd_q_kernel(const float* __restrict__ f0, const float* __restrict__ amp, const float* __restrict__ dist,
                             const u64* __restrict__ tab, const float* __restrict__ gout, float* __restrict__ q,
                             int F, int K, int T, int hop, double nyq)
{
    const int b = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float* fb = f0 + (size_t)b * F;
    const int j = t / hop, n = t - j * hop, j1 = min(j + 1, F - 1);
    const uint32_t X = sample_X(tab, b, F, hop, t);
    const int kmax = kmax_tiebreak(fb[j], fb[j1], K, T, F, t, nyq);
    const float w  = 0.5f - 0.5f * cospif((float)n / (float)hop);
    const float g0 = amp[(size_t)b * F + j], g1 = amp[(size_t)b * F + j1];
    const float* d0 = dist + ((size_t)b * F + j) * K;
    const float* d1 = dist + ((size_t)b * F + j1) * K;
    float acc = 0.f;
    uint32_t P = 0;
    for (int k = 1; k <= kmax; ++k) {
        const float ak = (g0 * d0[k - 1]) * (1.f - w) + (g1 * d1[k - 1]) * w;
        P += X;
        acc += ak * (float)k * cos_of<FAST>(P);
    }
    q[(size_t)b * T + t] = gout[(size_t)b * T + t] * 6.2831853071795864f * acc;
}

std::vector<torch::Tensor> v2_backward(torch::Tensor f0, torch::Tensor amp, torch::Tensor dist, torch::Tensor gout,
                                       int64_t T, double sr, bool fast_sin, bool need_f0)
{
    TORCH_CHECK(f0.is_cuda() && amp.is_cuda() && dist.is_cuda() && gout.is_cuda(), "tensors must be on CUDA");
    TORCH_CHECK(gout.scalar_type() == at::kFloat && gout.is_contiguous(), "grad_output must be contiguous float32");
    const int B = dist.size(0), F = dist.size(1), K = dist.size(2);
    const int hop = (int)(T / F);
    const double scale = 281474976710656.0 / sr, nyq = sr / 2.0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto tab = torch::empty({B, F, 3}, f0.options().dtype(at::kLong));
    frame_scan_kernel<<<B, 1024, 0, stream>>>(f0.data_ptr<float>(), (u64*)tab.data_ptr<int64_t>(), F, hop, scale);
    const u64* pt = (const u64*)tab.data_ptr<int64_t>();
    auto gdist = torch::empty({B, F, K}, dist.options());
    auto gamp = torch::empty({B, F}, dist.options());
    const int nb = K <= 64 ? 64 : 128;
    const size_t shm = (size_t)(2 * hop) * 12;
    dim3 ga((unsigned)F, (unsigned)B);
    if (fast_sin) bwd_amp_kernel<true><<<ga, nb, shm, stream>>>(f0.data_ptr<float>(), amp.data_ptr<float>(), dist.data_ptr<float>(),
                      pt, gout.data_ptr<float>(), gdist.data_ptr<float>(), gamp.data_ptr<float>(), F, K, (int)T, hop, nyq);
    else          bwd_amp_kernel<false><<<ga, nb, shm, stream>>>(f0.data_ptr<float>(), amp.data_ptr<float>(), dist.data_ptr<float>(),
                      pt, gout.data_ptr<float>(), gdist.data_ptr<float>(), gamp.data_ptr<float>(), F, K, (int)T, hop, nyq);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    torch::Tensor q = torch::empty({0}, dist.options());
    if (need_f0) {
        q = torch::empty({B, (long)T}, dist.options());
        dim3 gq((unsigned)((T + 255) / 256), (unsigned)B);
        if (fast_sin) bwd_q_kernel<true><<<gq, 256, 0, stream>>>(f0.data_ptr<float>(), amp.data_ptr<float>(), dist.data_ptr<float>(),
                          pt, gout.data_ptr<float>(), q.data_ptr<float>(), F, K, (int)T, hop, nyq);
        else          bwd_q_kernel<false><<<gq, 256, 0, stream>>>(f0.data_ptr<float>(), amp.data_ptr<float>(), dist.data_ptr<float>(),
                          pt, gout.data_ptr<float>(), q.data_ptr<float>(), F, K, (int)T, hop, nyq);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {gdist, gamp, q};
}
"""

_ext = load_inline(name="fused_v2_grad_ext", cpp_sources=_CPP, cuda_sources=_CUDA,
                   functions=["v2_backward"], extra_cuda_cflags=["-O3"], verbose=False)


def f0_grad_from_q(q, F, hop, sr):
    """dL/df0 [B,F] from Q [B,T]: suffix sum in fp64, then the linear-interpolation weights of each frame."""
    B, T = q.shape
    R = q.double().flip(1).cumsum(1).flip(1).view(B, F, hop)            # R(s) = sum_{t >= s} Q(t)
    n = torch.arange(hop, device=q.device, dtype=torch.float64) / hop
    left = (R * (1 - n)).sum(-1)                                         # frame i's weight on its own samples
    right = (R * n).sum(-1)                                              # weight of frame i+1 on frame i's samples
    g = left.clone()
    g[:, 1:] += right[:, :-1]
    g[:, -1] += right[:, -1]                                             # last frame: i1 = F-1 (held)
    return g / sr


class _V2Synth(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f0, amp, dist, T, sr, fast_sin):
        f0c, ampc, distc = f0[:, :, 0].contiguous(), amp[:, :, 0].contiguous(), dist.contiguous()
        ctx.save_for_backward(f0c, ampc, distc)
        ctx.T, ctx.sr, ctx.fast = int(T), float(sr), bool(fast_sin)
        return fused_v2._ext.fused_v2(f0c, ampc, distc, int(T), float(sr), bool(fast_sin), 256, True)

    @staticmethod
    def backward(ctx, gout):
        f0c, ampc, distc = ctx.saved_tensors
        need_f0 = ctx.needs_input_grad[0]
        gdist, gamp, q = _ext.v2_backward(f0c, ampc, distc, gout.contiguous().float(), ctx.T, ctx.sr, ctx.fast, need_f0)
        B, F, K = distc.shape
        gf0 = f0_grad_from_q(q, F, ctx.T // F, ctx.sr).to(f0c.dtype)[:, :, None] if need_f0 else None
        return gf0, gamp[:, :, None], gdist, None, None, None


def fused_v2_synthesis_grad(f0, amp, dist, T, sr=16000, fast_sin=False):
    """Differentiable v2: same inputs/outputs as ddsp_port.harmonic_synthesis (f0 [B,F,1], amp [B,F,1], dist [B,F,K] -> [B,T])."""
    return _V2Synth.apply(f0, amp, dist, T, sr, fast_sin)
