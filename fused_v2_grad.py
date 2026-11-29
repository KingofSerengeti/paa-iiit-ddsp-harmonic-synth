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
  Backward version 2 (default) rewrites the f0 sum: sum_s c_i(s) R(s) = sum_t Q(t) W_i(t) with W_i(t) = sum_{s <= t} c_i(s), which
  is a short closed form inside frames i-1 and i and, after them, equals the total weight of frame i (hop, or (hop+1)/2 for frame 0); so only per-frame sums of Q are needed (no scan over T).
  The Nyquist mask (k <= kmax) is a step function of f0; its derivative is zero almost everywhere, as with torch.where
  in ddsp_port.py. The phase used in the backward pass is the same integer phase as in the forward pass (P = k*X mod 2^32).
"""
import torch
from torch.utils.cpp_extension import load_inline
import fused_v2

_SRC = fused_v2._CUDA.split("torch::Tensor fused_v2(")[0]          # same device functions and forward kernels as v2

_CPP = ("std::vector<torch::Tensor> v2_backward(torch::Tensor f0, torch::Tensor amp, torch::Tensor dist, torch::Tensor gout, "
        "int64_t T, double sr, bool fast_sin, bool need_f0);"
        "std::vector<torch::Tensor> v2_backward2(torch::Tensor f0, torch::Tensor amp, torch::Tensor dist, torch::Tensor gout, "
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

// ---------------- backward version 2 ----------------
// amp/dist: one block per frame j computes each sine once for the frame's own samples and accumulates two sums:
//   C_L (weight 1-w, belongs to frame j) and C_R (weight w, belongs to frame j1). Results are added with atomicAdd into zeroed
//   outputs; every element receives exactly two additions onto 0 (contributions of the last frame are combined first), and
//   float addition is commutative, so the result does not depend on the order.
template <bool FAST>
__global__ void bwd2_amp_kernel(const float* __restrict__ f0, const float* __restrict__ amp, const float* __restrict__ dist,
                                const u64* __restrict__ tab, const float* __restrict__ gout, float* __restrict__ gdist,
                                float* __restrict__ gamp, int F, int K, int T, int hop, double nyq)
{
    extern __shared__ unsigned char smem[];
    const int j = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int j1 = min(j + 1, F - 1), t0 = j * hop;
    uint32_t* sX = (uint32_t*)smem;
    int* sK = (int*)(sX + hop);
    float* sL = (float*)(sK + hop);
    float* sR = sL + hop;
    const float* fb = f0 + (size_t)b * F;
    for (int n = tid; n < hop; n += blockDim.x) {
        const int t = t0 + n;
        const float w = 0.5f - 0.5f * cospif((float)n / (float)hop);
        const float g = gout[(size_t)b * T + t];
        sX[n] = sample_X(tab, b, F, hop, t);
        sK[n] = kmax_tiebreak(fb[j], fb[j1], K, T, F, t, nyq);
        sL[n] = g * (1.f - w);
        sR[n] = g * w;
    }
    __syncthreads();
    const float gj = amp[(size_t)b * F + j], gj1 = amp[(size_t)b * F + j1];
    float gaL = 0.f, gaR = 0.f;
    for (int k = tid + 1; k <= K; k += blockDim.x) {
        float CL = 0.f, CR = 0.f;
        for (int n = 0; n < hop; ++n)
            if (k <= sK[n]) { const float sv = sin_of<FAST>((uint32_t)k * sX[n]); CL += sL[n] * sv; CR += sR[n] * sv; }
        if (j1 == j) {
            atomicAdd(&gdist[((size_t)b * F + j) * K + (k - 1)], gj * (CL + CR));
            gaL += dist[((size_t)b * F + j) * K + (k - 1)] * (CL + CR);
        } else {
            atomicAdd(&gdist[((size_t)b * F + j) * K + (k - 1)], gj * CL);
            atomicAdd(&gdist[((size_t)b * F + j1) * K + (k - 1)], gj1 * CR);
            gaL += dist[((size_t)b * F + j) * K + (k - 1)] * CL;
            gaR += dist[((size_t)b * F + j1) * K + (k - 1)] * CR;
        }
    }
    for (int o = 16; o > 0; o >>= 1) { gaL += __shfl_down_sync(0xffffffffu, gaL, o); gaR += __shfl_down_sync(0xffffffffu, gaR, o); }
    __shared__ float wsL[32], wsR[32];
    if ((tid & 31) == 0) { wsL[tid >> 5] = gaL; wsR[tid >> 5] = gaR; }
    __syncthreads();
    if (tid < 32) {
        const bool on = tid < (int)((blockDim.x + 31) / 32);
        float vL = on ? wsL[tid] : 0.f, vR = on ? wsR[tid] : 0.f;
        for (int o = 16; o > 0; o >>= 1) { vL += __shfl_down_sync(0xffffffffu, vL, o); vR += __shfl_down_sync(0xffffffffu, vR, o); }
        if (tid == 0) {
            atomicAdd(&gamp[(size_t)b * F + j], vL);
            if (j1 != j) atomicAdd(&gamp[(size_t)b * F + j1], vR);
        }
    }
}

// f0: one block per frame (blockDim >= hop). With Q(t) = G(t) dy/dphi(t), sample n of frame j adds (fp64)
//   S_j += Q,  LA_j += Q * ((j>0 ? (hop-1)/2 : 0) + (j<F-1 ? (n+1) - n(n+1)/(2 hop) : n+1)),  LB_j += Q * n(n+1)/(2 hop)  (j < F-1).
//   Then sr * dL/df0_i = LA_i + LB_{i-1} + c_i * sum_{j > i} S_j, c_i = hop for i >= 1 and (hop+1)/2 for i = 0
//   (the total interpolation weight of frame i; derivation in the module docstring).
template <bool FAST>
__global__ void bwd2_f0_kernel(const float* __restrict__ f0, const float* __restrict__ amp, const float* __restrict__ dist,
                               const u64* __restrict__ tab, const float* __restrict__ gout, double* __restrict__ out3,
                               int F, int K, int T, int hop, double nyq)
{
    const int j = blockIdx.x, b = blockIdx.y, n = threadIdx.x, tid = threadIdx.x;
    double vS = 0.0, vA = 0.0, vB = 0.0;
    if (n < hop) {
        const int t = j * hop + n, j1 = min(j + 1, F - 1);
        const float* fb = f0 + (size_t)b * F;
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
        const double Q = (double)(gout[(size_t)b * T + t] * 6.2831853071795864f * acc);
        const double tri = (double)n * (double)(n + 1) / (2.0 * hop);
        vS = Q;
        vA = Q * ((j > 0 ? 0.5 * (hop - 1) : 0.0) + (j < F - 1 ? (double)(n + 1) - tri : (double)(n + 1)));
        vB = (j < F - 1) ? Q * tri : 0.0;
    }
    for (int o = 16; o > 0; o >>= 1) {
        vS += __shfl_down_sync(0xffffffffu, vS, o); vA += __shfl_down_sync(0xffffffffu, vA, o); vB += __shfl_down_sync(0xffffffffu, vB, o);
    }
    __shared__ double ws[3][32];
    if ((tid & 31) == 0) { ws[0][tid >> 5] = vS; ws[1][tid >> 5] = vA; ws[2][tid >> 5] = vB; }
    __syncthreads();
    if (tid < 32) {
        const bool on = tid < (int)((blockDim.x + 31) / 32);
        double a = on ? ws[0][tid] : 0.0, c = on ? ws[1][tid] : 0.0, d = on ? ws[2][tid] : 0.0;
        for (int o = 16; o > 0; o >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, o); c += __shfl_down_sync(0xffffffffu, c, o); d += __shfl_down_sync(0xffffffffu, d, o);
        }
        if (tid == 0) { double* e = out3 + ((size_t)b * F + j) * 3; e[0] = a; e[1] = c; e[2] = d; }
    }
}

std::vector<torch::Tensor> v2_backward2(torch::Tensor f0, torch::Tensor amp, torch::Tensor dist, torch::Tensor gout,
                                        int64_t T, double sr, bool fast_sin, bool need_f0)
{
    TORCH_CHECK(f0.is_cuda() && amp.is_cuda() && dist.is_cuda() && gout.is_cuda(), "tensors must be on CUDA");
    TORCH_CHECK(gout.scalar_type() == at::kFloat && gout.is_contiguous(), "grad_output must be contiguous float32");
    const int B = dist.size(0), F = dist.size(1), K = dist.size(2);
    const int hop = (int)(T / F);
    TORCH_CHECK(hop <= 1024, "backward2 needs hop <= 1024");
    const double scale = 281474976710656.0 / sr, nyq = sr / 2.0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto tab = torch::empty({B, F, 3}, f0.options().dtype(at::kLong));
    frame_scan_kernel<<<B, 1024, 0, stream>>>(f0.data_ptr<float>(), (u64*)tab.data_ptr<int64_t>(), F, hop, scale);
    const u64* pt = (const u64*)tab.data_ptr<int64_t>();
    auto gdist = torch::zeros({B, F, K}, dist.options());
    auto gamp = torch::zeros({B, F}, dist.options());
    const int nb = K <= 64 ? 64 : 128;
    const size_t shm = (size_t)hop * 16;
    dim3 grid((unsigned)F, (unsigned)B);
    if (fast_sin) bwd2_amp_kernel<true><<<grid, nb, shm, stream>>>(f0.data_ptr<float>(), amp.data_ptr<float>(), dist.data_ptr<float>(),
                      pt, gout.data_ptr<float>(), gdist.data_ptr<float>(), gamp.data_ptr<float>(), F, K, (int)T, hop, nyq);
    else          bwd2_amp_kernel<false><<<grid, nb, shm, stream>>>(f0.data_ptr<float>(), amp.data_ptr<float>(), dist.data_ptr<float>(),
                      pt, gout.data_ptr<float>(), gdist.data_ptr<float>(), gamp.data_ptr<float>(), F, K, (int)T, hop, nyq);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    torch::Tensor s3 = torch::empty({0}, dist.options().dtype(at::kDouble));
    if (need_f0) {
        s3 = torch::empty({B, F, 3}, dist.options().dtype(at::kDouble));
        const int nt = ((hop + 31) / 32) * 32;
        if (fast_sin) bwd2_f0_kernel<true><<<grid, nt, 0, stream>>>(f0.data_ptr<float>(), amp.data_ptr<float>(), dist.data_ptr<float>(),
                          pt, gout.data_ptr<float>(), s3.data_ptr<double>(), F, K, (int)T, hop, nyq);
        else          bwd2_f0_kernel<false><<<grid, nt, 0, stream>>>(f0.data_ptr<float>(), amp.data_ptr<float>(), dist.data_ptr<float>(),
                          pt, gout.data_ptr<float>(), s3.data_ptr<double>(), F, K, (int)T, hop, nyq);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {gdist, gamp, s3};
}
"""

_ext = load_inline(name="fused_v2_grad_ext", cpp_sources=_CPP, cuda_sources=_CUDA,
                   functions=["v2_backward", "v2_backward2"], extra_cuda_cflags=["-O3"], verbose=False)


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


def f0_grad_from_frames(s3, hop, sr):
    """Backward version 2: dL/df0 [B,F] from per-frame fp64 sums s3 [B,F,3] = (S_j, LA_j, LB_j)."""
    S, LA, LB = s3.unbind(-1)
    after = S.flip(1).cumsum(1).flip(1) - S                              # sum_{j > i} S_j
    g = LA + hop * after                                                 # total weight of frame i over its samples: hop (i >= 1)
    g[:, 0] = LA[:, 0] + 0.5 * (hop + 1) * after[:, 0]                   # frame 0 has no previous frame: (hop + 1) / 2
    g[:, 1:] += LB[:, :-1]
    return g / sr


class _V2Synth(torch.autograd.Function):
    @staticmethod
    def forward(ctx, f0, amp, dist, T, sr, fast_sin, bwd):
        f0c, ampc, distc = f0[:, :, 0].contiguous(), amp[:, :, 0].contiguous(), dist.contiguous()
        ctx.save_for_backward(f0c, ampc, distc)
        ctx.T, ctx.sr, ctx.fast, ctx.bwd = int(T), float(sr), bool(fast_sin), int(bwd)
        return fused_v2._ext.fused_v2(f0c, ampc, distc, int(T), float(sr), bool(fast_sin), 256, True)

    @staticmethod
    def backward(ctx, gout):
        f0c, ampc, distc = ctx.saved_tensors
        need_f0 = ctx.needs_input_grad[0]
        B, F, K = distc.shape
        g = gout.contiguous().float()
        if ctx.bwd == 1:
            gdist, gamp, q = _ext.v2_backward(f0c, ampc, distc, g, ctx.T, ctx.sr, ctx.fast, need_f0)
            gf0 = f0_grad_from_q(q, F, ctx.T // F, ctx.sr) if need_f0 else None
        else:
            gdist, gamp, s3 = _ext.v2_backward2(f0c, ampc, distc, g, ctx.T, ctx.sr, ctx.fast, need_f0)
            gf0 = f0_grad_from_frames(s3, ctx.T // F, ctx.sr) if need_f0 else None
        gf0 = gf0.to(f0c.dtype)[:, :, None] if need_f0 else None
        return gf0, gamp[:, :, None], gdist, None, None, None, None


def fused_v2_synthesis_grad(f0, amp, dist, T, sr=16000, fast_sin=False, bwd=2):
    """Differentiable v2: same inputs/outputs as ddsp_port.harmonic_synthesis (f0 [B,F,1], amp [B,F,1], dist [B,F,K] -> [B,T]).
    bwd=2 (default): each sine computed once per sample in the amp/dist kernel; f0 gradient from per-frame sums.
    bwd=1: first version (each sine computed for both frames it feeds; fp64 suffix sum over all samples in PyTorch)."""
    return _V2Synth.apply(f0, amp, dist, T, sr, fast_sin, bwd)
