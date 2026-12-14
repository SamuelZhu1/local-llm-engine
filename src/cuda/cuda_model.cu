// CUDA backend: kernels and host code. See cuda_model.h for the overview.
#include "cuda_model.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace lle {

namespace {

constexpr int kG = 64;          // quantization group (same as the CPU engine)
constexpr int kWarpRows = 8;    // rows per block in the warp-per-row matvec
constexpr int kThreadRows = 128;
constexpr int kTile = 16;       // rows per tile in the tiled layout

#define CK(call)                                                                  \
  do {                                                                            \
    cudaError_t e_ = (call);                                                      \
    if (e_ != cudaSuccess)                                                        \
      throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(e_)); \
  } while (0)
#define CB(call)                                                                  \
  do {                                                                            \
    cublasStatus_t s_ = (call);                                                   \
    if (s_ != CUBLAS_STATUS_SUCCESS)                                              \
      throw std::runtime_error(std::string(#call) + ": cuBLAS status " + std::to_string(int(s_))); \
  } while (0)

// ---------------------------------------------------------------- helpers

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// Block-wide sum; every thread gets the result. `red` holds 32 floats.
__device__ float block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  const int nw = (blockDim.x + 31) >> 5;
  v = lane < nw ? red[lane] : 0.0f;
  return warp_sum(v);
}
__device__ float block_max(float v, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  const int nw = (blockDim.x + 31) >> 5;
  v = lane < nw ? red[lane] : -INFINITY;
  return warp_max(v);
}

// 16 INT8 weights (one 16-byte load) times 16 activations.
__device__ __forceinline__ float dot16(const int4 w, const float* x) {
  const char4* c = reinterpret_cast<const char4*>(&w);
  float a = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    a += c[j].x * x[4 * j] + c[j].y * x[4 * j + 1] + c[j].z * x[4 * j + 2] + c[j].w * x[4 * j + 3];
  }
  return a;
}

__device__ __forceinline__ float silu(float g) { return g / (1.0f + __expf(-g)); }

// Loads x[0..n) into shared memory and returns 1/rms(x) when norm is set
// (else 1). Every thread of the block must call it.
__device__ float load_x(const float* __restrict__ x, float* xs, int n, bool norm, float eps,
                        float* red) {
  float ss = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = x[i];
    xs[i] = v;
    ss += v * v;
  }
  if (!norm) {
    __syncthreads();
    return 1.0f;
  }
  ss = block_sum(ss, red);  // block_sum syncs, so xs is visible afterwards
  return rsqrtf(ss / n + eps);
}

// One row of a row-major INT8 matrix dotted with xs, split across a warp.
__device__ __forceinline__ float warp_row_dot(const int8_t* __restrict__ q,
                                              const float* __restrict__ s, int row, int cols,
                                              const float* xs) {
  const int lane = threadIdx.x & 31;
  const int4* w = reinterpret_cast<const int4*>(q + static_cast<size_t>(row) * cols);
  const float* sr = s + static_cast<size_t>(row) * (cols / kG);
  float acc = 0.0f;
  for (int c = lane; c < cols / 16; c += 32) acc += dot16(__ldg(w + c), xs + 16 * c) * __ldg(sr + c / 4);
  return warp_sum(acc);
}

// ---------------------------------------------------------------- decode kernels

// y[r] (+)= (W[r] . x) * rinv + bias[r], one warp per row.
__global__ void k_matvec_warp(const int8_t* __restrict__ q, const float* __restrict__ s,
                              const float* __restrict__ x, float* __restrict__ y,
                              const float* __restrict__ bias, int rows, int cols, int accumulate,
                              int norm, float eps) {
  extern __shared__ float xs[];
  __shared__ float red[32];
  const float rinv = load_x(x, xs, cols, norm, eps, red);
  const int r = blockIdx.x * kWarpRows + (threadIdx.x >> 5);
  if (r >= rows) return;
  float v = warp_row_dot(q, s, r, cols, xs) * rinv;
  if ((threadIdx.x & 31) == 0) {
    if (bias) v += bias[r];
    y[r] = accumulate ? y[r] + v : v;
  }
}

// One thread per row. TILED: weights in 16-row tiles where the 16-byte chunk
// c of rows r0..r0+15 sits together, so the 16 threads of a tile read 256
// contiguous bytes per step. Row-major: each thread walks its own row, so a
// warp's 32 loads land in 32 different rows.
template <bool TILED>
__global__ void k_matvec_thread(const int8_t* __restrict__ q, const float* __restrict__ s,
                                const float* __restrict__ x, float* __restrict__ y,
                                const float* __restrict__ bias, int rows, int cols, int accumulate,
                                int norm, float eps) {
  extern __shared__ float xs[];
  __shared__ float red[32];
  const float rinv = load_x(x, xs, cols, norm, eps, red);
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const int chunks = cols / 16, groups = cols / kG;
  float acc = 0.0f;
  if (TILED) {
    const int tile = r / kTile, rr = r % kTile;
    const int4* w = reinterpret_cast<const int4*>(q) + static_cast<size_t>(tile) * chunks * kTile + rr;
    const float* sr = s + static_cast<size_t>(tile) * groups * kTile + rr;
    for (int g = 0; g < groups; ++g) {
      float a = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) a += dot16(__ldg(w + (4 * g + k) * kTile), xs + 64 * g + 16 * k);
      acc += a * __ldg(sr + g * kTile);
    }
  } else {
    const int4* w = reinterpret_cast<const int4*>(q + static_cast<size_t>(r) * cols);
    const float* sr = s + static_cast<size_t>(r) * groups;
    for (int g = 0; g < groups; ++g) {
      float a = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) a += dot16(__ldg(w + 4 * g + k), xs + 64 * g + 16 * k);
      acc += a * __ldg(sr + g);
    }
  }
  float v = acc * rinv;
  if (bias) v += bias[r];
  y[r] = accumulate ? y[r] + v : v;
}

// Fused: RMSNorm scale + QKV matvec + bias + RoPE + KV-cache write.
// One block per head slice (n_heads query heads, then n_kv key heads, then
// n_kv value heads), so the RoPE pair (i, i + hd/2) is in one block.
__global__ void k_qkv_rope_kv(const int8_t* __restrict__ q, const float* __restrict__ s,
                              const float* __restrict__ bias, const float* __restrict__ x, int H,
                              float eps, const float* __restrict__ rcos,
                              const float* __restrict__ rsin, const int* __restrict__ pos_dev,
                              float* __restrict__ qout, float* __restrict__ kc,
                              float* __restrict__ vc, int n_heads, int n_kv, int hd, int max_ctx) {
  extern __shared__ float sh[];
  float* xs = sh;
  float* out = sh + H;
  __shared__ float red[32];
  const float rinv = load_x(x, xs, H, true, eps, red);
  const int b = blockIdx.x, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int i = warp; i < hd; i += nw) {
    const int r = b * hd + i;
    const float v = warp_row_dot(q, s, r, H, xs);
    if ((threadIdx.x & 31) == 0) out[i] = v * rinv + bias[r];
  }
  __syncthreads();
  const int pos = *pos_dev, half = hd / 2;
  if (b < n_heads + n_kv) {  // query or key head: rotate
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
      const float c = rcos[pos * half + i], sn = rsin[pos * half + i];
      const float a = out[i], bb = out[i + half];
      out[i] = a * c - bb * sn;
      out[i + half] = bb * c + a * sn;
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < hd; i += blockDim.x) {
    if (b < n_heads) {
      qout[b * hd + i] = out[i];
    } else if (b < n_heads + n_kv) {
      kc[(static_cast<size_t>(b - n_heads) * max_ctx + pos) * hd + i] = out[i];
    } else {
      vc[(static_cast<size_t>(b - n_heads - n_kv) * max_ctx + pos) * hd + i] = out[i];
    }
  }
}

// Fused: RMSNorm scale + gate/up matvec (interleaved rows) + SiLU(gate) * up.
__global__ void k_gateup_swiglu(const int8_t* __restrict__ q, const float* __restrict__ s,
                                const float* __restrict__ x, float* __restrict__ h, int inter,
                                int cols, float eps) {
  extern __shared__ float xs[];
  __shared__ float red[32];
  const float rinv = load_x(x, xs, cols, true, eps, red);
  const int i = blockIdx.x * kWarpRows + (threadIdx.x >> 5);
  if (i >= inter) return;
  const float g = warp_row_dot(q, s, 2 * i, cols, xs) * rinv;
  const float u = warp_row_dot(q, s, 2 * i + 1, cols, xs) * rinv;
  if ((threadIdx.x & 31) == 0) h[i] = silu(g) * u;
}

// Causal attention for T query tokens: grid (n_heads, T). Query t sits at
// position pos0 + t and sees positions [0, pos0 + t]. Scores live in shared
// memory (max_ctx floats); one warp per key position for the scores, then
// threads split (position group, dim) for the weighted sum of V.
__global__ void k_attention(const float* __restrict__ q, int qstride,
                            const float* __restrict__ kc, const float* __restrict__ vc,
                            float* __restrict__ out, int ostride, const int* __restrict__ pos_dev,
                            int group, int hd, int max_ctx, float scale) {
  extern __shared__ float sh[];
  float* qs = sh;
  float* sc = sh + hd;
  float* part = sc + max_ctx;
  __shared__ float red[32];
  const int h = blockIdx.x, t = blockIdx.y;
  const int n = *pos_dev + t + 1;
  const int kvh = h / group;
  const float* K = kc + static_cast<size_t>(kvh) * max_ctx * hd;
  const float* V = vc + static_cast<size_t>(kvh) * max_ctx * hd;
  for (int d = threadIdx.x; d < hd; d += blockDim.x) qs[d] = q[static_cast<size_t>(t) * qstride + h * hd + d];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int j = warp; j < n; j += nw) {
    float a = 0.0f;
    for (int d = lane; d < hd; d += 32) a += qs[d] * K[static_cast<size_t>(j) * hd + d];
    a = warp_sum(a);
    if (lane == 0) sc[j] = a * scale;
  }
  __syncthreads();
  float m = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, sc[j]);
  m = block_max(m, red);
  float l = 0.0f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    const float p = __expf(sc[j] - m);
    sc[j] = p;
    l += p;
  }
  l = block_sum(l, red);  // also makes the sc[] writes visible
  const int G = blockDim.x / hd, g = threadIdx.x / hd, d = threadIdx.x % hd;
  float acc = 0.0f;
  if (g < G)
    for (int j = g; j < n; j += G) acc += sc[j] * V[static_cast<size_t>(j) * hd + d];
  part[threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.x < hd) {
    float o = 0.0f;
    for (int k = 0; k < G; ++k) o += part[k * hd + threadIdx.x];
    out[static_cast<size_t>(t) * ostride + h * hd + threadIdx.x] = o / l;
  }
}

// out[t] = x[t] * rinv(x[t]) * gamma (gamma may be null). One block per row.
__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ gamma,
                          float* __restrict__ out, int H, float eps) {
  __shared__ float red[32];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) ss += xr[i] * xr[i];
  const float r = rsqrtf(block_sum(ss, red) / H + eps);
  float* o = out + static_cast<size_t>(blockIdx.x) * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) o[i] = xr[i] * r * (gamma ? gamma[i] : 1.0f);
}

__global__ void k_rinv(const float* __restrict__ x, float* __restrict__ rinv, int H, float eps) {
  __shared__ float red[32];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * H;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < H; i += blockDim.x) ss += xr[i] * xr[i];
  ss = block_sum(ss, red);
  if (threadIdx.x == 0) rinv[blockIdx.x] = rsqrtf(ss / H + eps);
}

// Normalized (optional) FP32 -> FP16 rows for the cuBLAS path.
__global__ void k_norm_cast(const float* __restrict__ x, __half* __restrict__ xh, int H, int norm,
                            float eps) {
  __shared__ float red[32];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * H;
  float r = 1.0f;
  if (norm) {
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += xr[i] * xr[i];
    r = rsqrtf(block_sum(ss, red) / H + eps);
  }
  __half* o = xh + static_cast<size_t>(blockIdx.x) * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) o[i] = __float2half(xr[i] * r);
}

// Unfused decode: RoPE in place on the q and k heads of one qkv row.
__global__ void k_rope_qk(float* __restrict__ qkv, const float* __restrict__ rcos,
                          const float* __restrict__ rsin, const int* __restrict__ pos_dev,
                          int heads, int hd) {
  const int half = hd / 2, pos = *pos_dev;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= heads * half) return;
  const int h = idx / half, i = idx % half;
  float* v = qkv + h * hd;
  const float c = rcos[pos * half + i], sn = rsin[pos * half + i];
  const float a = v[i], b = v[i + half];
  v[i] = a * c - b * sn;
  v[i + half] = b * c + a * sn;
}

// Unfused decode: copy this token's k and v heads into the cache.
__global__ void k_kv_write(const float* __restrict__ kv, float* __restrict__ kc,
                           float* __restrict__ vc, const int* __restrict__ pos_dev, int n_kv,
                           int hd, int max_ctx) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x, kvdim = n_kv * hd;
  if (idx >= 2 * kvdim) return;
  const int pos = *pos_dev;
  const int which = idx / kvdim, j = idx % kvdim, h = j / hd, i = j % hd;
  float* dst = which ? vc : kc;
  dst[(static_cast<size_t>(h) * max_ctx + pos) * hd + i] = kv[idx];
}

__global__ void k_add(float* __restrict__ x, const float* __restrict__ y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += y[i];
}

// h[t][i] = silu(g * r) * (u * r), gate/up interleaved; r = rinv[t] or 1.
__global__ void k_swiglu(const float* __restrict__ gu, float* __restrict__ h,
                         const float* __restrict__ rinv, int T, int inter) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= static_cast<size_t>(T) * inter) return;
  const int t = static_cast<int>(idx / inter), i = static_cast<int>(idx % inter);
  const float r = rinv ? rinv[t] : 1.0f;
  const float* row = gu + static_cast<size_t>(t) * 2 * inter;
  h[idx] = silu(row[2 * i] * r) * (row[2 * i + 1] * r);
}

// Embedding rows for T tokens (INT8 embedding table).
__global__ void k_embed(const int* __restrict__ tok, const int8_t* __restrict__ q,
                        const float* __restrict__ s, float* __restrict__ x, int H) {
  const int t = blockIdx.x, id = tok[t];
  for (int i = threadIdx.x; i < H; i += blockDim.x)
    x[static_cast<size_t>(t) * H + i] =
        q[static_cast<size_t>(id) * H + i] * s[static_cast<size_t>(id) * (H / kG) + i / kG];
}

// Greedy pick on the device: writes the token for the next step, records it
// in hist[pos + 1] and advances pos, so a captured decode graph can replay
// with no host work between steps.
__global__ void k_argmax(const float* __restrict__ logits, int n, int* __restrict__ tok,
                         int* __restrict__ pos, int* __restrict__ hist, int hist_len) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  float best = -INFINITY;
  int idx = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (logits[i] > best) { best = logits[i]; idx = i; }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best, o);
    const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
    if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { bv[warp] = best; bi[warp] = idx; }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int nw = (blockDim.x + 31) >> 5;
    for (int w = 1; w < nw; ++w)
      if (bv[w] > best || (bv[w] == best && bi[w] < idx)) { best = bv[w]; idx = bi[w]; }
    const int p = *pos + 1;
    *tok = idx;
    if (p < hist_len) hist[p] = idx;
    *pos = p;
  }
}

// Sets the device-side token and position. Kernel arguments are copied at
// launch, so back-to-back calls never race on a shared host buffer.
__global__ void k_set_state(int* __restrict__ tok, int* __restrict__ pos, int token, int p) {
  if (token >= 0) *tok = token;
  *pos = p;
}

// ---------------------------------------------------------------- prefill kernels

// Bias, optional rinv scale, RoPE and KV write for T rows of raw QKV output.
// grid (n_heads + 2 n_kv, T), block = hd threads.
__global__ void k_bias_rope_kv(const float* __restrict__ qkv, const float* __restrict__ rinv,
                               const float* __restrict__ bias, const float* __restrict__ rcos,
                               const float* __restrict__ rsin, const int* __restrict__ pos_dev,
                               float* __restrict__ qbuf, float* __restrict__ kc,
                               float* __restrict__ vc, int n_heads, int n_kv, int hd,
                               int max_ctx) {
  extern __shared__ float v[];
  const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
  const int qkvdim = (n_heads + 2 * n_kv) * hd, half = hd / 2;
  const float r = rinv ? rinv[t] : 1.0f;
  v[i] = qkv[static_cast<size_t>(t) * qkvdim + b * hd + i] * r + bias[b * hd + i];
  __syncthreads();
  const int pos = *pos_dev + t;
  float o = v[i];
  if (b < n_heads + n_kv) {
    const int k = i < half ? i : i - half;
    const float c = rcos[pos * half + k], sn = rsin[pos * half + k];
    o = i < half ? v[i] * c - v[i + half] * sn : v[i] * c + v[i - half] * sn;
  }
  if (b < n_heads)
    qbuf[static_cast<size_t>(t) * n_heads * hd + b * hd + i] = o;
  else if (b < n_heads + n_kv)
    kc[(static_cast<size_t>(b - n_heads) * max_ctx + pos) * hd + i] = o;
  else
    vc[(static_cast<size_t>(b - n_heads - n_kv) * max_ctx + pos) * hd + i] = o;
}

// Custom prefill GEMM: Y[t][r] (+)= sum_k W[r][k] X[t][k], W INT8 with a
// scale per 64 columns. Block tile: 64 weight rows x 64 tokens, K step 64
// (one scale group, so each row needs one scale per step). The INT8 tile is
// dequantized once into shared memory and reused by all 64 tokens. 256
// threads, each computing a 4 x 4 block of outputs.
constexpr int GB = 64;
__global__ void __launch_bounds__(256)
    k_gemm_q8(const int8_t* __restrict__ q, const float* __restrict__ s,
              const float* __restrict__ X, float* __restrict__ Y, int T, int N, int K,
              int accumulate) {
  __shared__ __align__(16) float Ws[GB][GB];  // [k][row]
  __shared__ __align__(16) float Xs[GB][GB];  // [k][token]
  const int r0 = blockIdx.x * GB, t0 = blockIdx.y * GB, tid = threadIdx.x;
  const int ty = tid / 16, tx = tid % 16;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < K; k0 += GB) {
    {  // W tile: thread loads 16 bytes of row lr
      const int lr = tid / 4, lk = (tid % 4) * 16, r = r0 + lr;
      if (r < N) {
        const int4 w = *reinterpret_cast<const int4*>(q + static_cast<size_t>(r) * K + k0 + lk);
        const float sc = s[static_cast<size_t>(r) * (K / kG) + k0 / kG];
        const char* c = reinterpret_cast<const char*>(&w);
#pragma unroll
        for (int j = 0; j < 16; ++j) Ws[lk + j][lr] = c[j] * sc;
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) Ws[lk + j][lr] = 0.0f;
      }
    }
    {  // X tile: thread loads 16 floats of token lt
      const int lt = tid / 4, lk = (tid % 4) * 16, t = t0 + lt;
      if (t < T) {
        const float4* xp = reinterpret_cast<const float4*>(X + static_cast<size_t>(t) * K + k0 + lk);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float4 f = xp[j];
          Xs[lk + 4 * j][lt] = f.x;
          Xs[lk + 4 * j + 1][lt] = f.y;
          Xs[lk + 4 * j + 2][lt] = f.z;
          Xs[lk + 4 * j + 3][lt] = f.w;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) Xs[lk + j][lt] = 0.0f;
      }
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < GB; ++k) {
      const float4 a = *reinterpret_cast<const float4*>(&Ws[k][ty * 4]);
      const float4 b = *reinterpret_cast<const float4*>(&Xs[k][tx * 4]);
      const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + ty * 4 + i;
    if (r >= N) continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int t = t0 + tx * 4 + j;
      if (t >= T) continue;
      float* yp = Y + static_cast<size_t>(t) * N + r;
      *yp = accumulate ? *yp + acc[i][j] : acc[i][j];
    }
  }
}

// Dequantize an INT8 matrix to FP16 (once, at load, for the cuBLAS path).
__global__ void k_dequant_half(const int8_t* __restrict__ q, const float* __restrict__ s,
                               __half* __restrict__ out, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __float2half(q[i] * s[i / kG]);
}

inline unsigned blocks(size_t n, unsigned b) { return static_cast<unsigned>((n + b - 1) / b); }

// ---------------------------------------------------------------- weights file

struct Header {
  char magic[4];
  uint32_t version, dtype, n_layers, hidden, inter, n_heads, n_kv_heads, head_dim, vocab;
  float eps, rope_theta;
};

}  // namespace

struct DMat {
  int8_t* q = nullptr;
  float* s = nullptr;
  int8_t* qt = nullptr;  // tiled copy (built on demand)
  float* st = nullptr;
  __half* h = nullptr;   // FP16 copy for cuBLAS (built on demand)
  int rows = 0, cols = 0;
  std::vector<int8_t> host_q;  // kept only until the tiled copy is built
  std::vector<float> host_s;
};

struct CudaModel::Impl {
  int L = 0, H = 0, I = 0, nh = 0, nkv = 0, hd = 0, V = 0;
  float eps = 1e-6f, theta = 1e6f;
  int qdim = 0, kvdim = 0, qkvdim = 0;
  int max_ctx = 0, max_chunk = 0;

  std::vector<float*> bqkv;
  std::vector<DMat> wqkv, wo, wgu, wd;
  DMat embed;
  float* final_norm = nullptr;
  float *rcos = nullptr, *rsin = nullptr;

  // activations (sized for one prefill chunk) and caches
  float *x = nullptr, *xb = nullptr, *qkv = nullptr, *qb = nullptr, *att = nullptr,
        *tmp = nullptr, *gu = nullptr, *h = nullptr, *rinv = nullptr, *logits = nullptr;
  __half *xh = nullptr, *hh = nullptr;
  float *kc = nullptr, *vc = nullptr;
  int *tok = nullptr, *posd = nullptr, *hist = nullptr, *toks = nullptr;

  cudaStream_t st = nullptr;
  cublasHandle_t blas = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  cudaGraph_t graph = nullptr;
  int graph_fused = -1, graph_layout = -1;
  std::vector<void*> allocs;
  size_t bytes = 0;

  template <typename T>
  T* alloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T) + 16));
    allocs.push_back(p);
    bytes += n * sizeof(T);
    return static_cast<T*>(p);
  }
  template <typename T>
  T* upload(const T* src, size_t n) {
    T* d = alloc<T>(n);
    CK(cudaMemcpy(d, src, n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
  }

  size_t layer_kv() const { return static_cast<size_t>(nkv) * max_ctx * hd; }
  float* kcl(int l) const { return kc + l * layer_kv(); }
  float* vcl(int l) const { return vc + l * layer_kv(); }

  void ensure_tiled(DMat& m) {
    if (m.qt) return;
    const int rows_p = (m.rows + kTile - 1) / kTile * kTile, chunks = m.cols / 16, groups = m.cols / kG;
    std::vector<int8_t> qt(static_cast<size_t>(rows_p) * m.cols, 0);
    std::vector<float> stv(static_cast<size_t>(rows_p) * groups, 0.0f);
    for (int r = 0; r < m.rows; ++r) {
      const int tile = r / kTile, rr = r % kTile;
      for (int c = 0; c < chunks; ++c)
        std::memcpy(&qt[((static_cast<size_t>(tile) * chunks + c) * kTile + rr) * 16],
                    &m.host_q[static_cast<size_t>(r) * m.cols + 16 * c], 16);
      for (int g = 0; g < groups; ++g)
        stv[(static_cast<size_t>(tile) * groups + g) * kTile + rr] = m.host_s[static_cast<size_t>(r) * groups + g];
    }
    m.qt = upload(qt.data(), qt.size());
    m.st = upload(stv.data(), stv.size());
  }
  void ensure_half(DMat& m) {
    if (m.h) return;
    const size_t n = static_cast<size_t>(m.rows) * m.cols;
    m.h = alloc<__half>(n);
    k_dequant_half<<<blocks(n, 256), 256, 0, st>>>(m.q, m.s, m.h, n);
    CK(cudaGetLastError());
  }

  // y (+)= W x for one token with the chosen decode layout.
  void matvec(const DMat& m, MatvecLayout lay, const float* xin, float* y, const float* bias,
              bool accumulate, bool norm) {
    const size_t shm = m.cols * sizeof(float);
    switch (lay) {
      case MatvecLayout::kWarpRow:
        k_matvec_warp<<<blocks(m.rows, kWarpRows), 32 * kWarpRows, shm, st>>>(
            m.q, m.s, xin, y, bias, m.rows, m.cols, accumulate, norm, eps);
        break;
      case MatvecLayout::kThreadRow:
        k_matvec_thread<false><<<blocks(m.rows, kThreadRows), kThreadRows, shm, st>>>(
            m.q, m.s, xin, y, bias, m.rows, m.cols, accumulate, norm, eps);
        break;
      case MatvecLayout::kThreadTiled:
        k_matvec_thread<true><<<blocks(m.rows, kThreadRows), kThreadRows, shm, st>>>(
            m.qt, m.st, xin, y, bias, m.rows, m.cols, accumulate, norm, eps);
        break;
    }
  }

  size_t attn_shm() const { return (hd + max_ctx + 256) * sizeof(float); }

  // Fused decode step: 5 launches per layer + embed, final norm, lm_head, argmax.
  void step_fused() {
    k_embed<<<1, 256, 0, st>>>(tok, embed.q, embed.s, x, H);
    for (int l = 0; l < L; ++l) {
      k_qkv_rope_kv<<<nh + 2 * nkv, 256, (H + hd) * sizeof(float), st>>>(
          wqkv[l].q, wqkv[l].s, bqkv[l], x, H, eps, rcos, rsin, posd, qb, kcl(l), vcl(l), nh, nkv,
          hd, max_ctx);
      k_attention<<<dim3(nh, 1), 256, attn_shm(), st>>>(qb, qdim, kcl(l), vcl(l), att, qdim, posd,
                                                         nh / nkv, hd, max_ctx, 1.0f / sqrtf(float(hd)));
      matvec(wo[l], MatvecLayout::kWarpRow, att, x, nullptr, true, false);
      k_gateup_swiglu<<<blocks(I, kWarpRows), 32 * kWarpRows, H * sizeof(float), st>>>(
          wgu[l].q, wgu[l].s, x, h, I, H, eps);
      matvec(wd[l], MatvecLayout::kWarpRow, h, x, nullptr, true, false);
    }
    finish_step();
  }

  // Unfused decode step: one kernel per operation (12 per layer).
  void step_unfused(MatvecLayout lay) {
    k_embed<<<1, 256, 0, st>>>(tok, embed.q, embed.s, x, H);
    for (int l = 0; l < L; ++l) {
      k_rmsnorm<<<1, 256, 0, st>>>(x, nullptr, xb, H, eps);
      matvec(wqkv[l], lay, xb, qkv, bqkv[l], false, false);
      k_rope_qk<<<blocks((nh + nkv) * hd / 2, 128), 128, 0, st>>>(qkv, rcos, rsin, posd, nh + nkv, hd);
      k_kv_write<<<blocks(2 * kvdim, 128), 128, 0, st>>>(qkv + qdim, kcl(l), vcl(l), posd, nkv, hd, max_ctx);
      k_attention<<<dim3(nh, 1), 256, attn_shm(), st>>>(qkv, qkvdim, kcl(l), vcl(l), att, qdim, posd,
                                                         nh / nkv, hd, max_ctx, 1.0f / sqrtf(float(hd)));
      matvec(wo[l], lay, att, tmp, nullptr, false, false);
      k_add<<<blocks(H, 256), 256, 0, st>>>(x, tmp, H);
      k_rmsnorm<<<1, 256, 0, st>>>(x, nullptr, xb, H, eps);
      matvec(wgu[l], lay, xb, gu, nullptr, false, false);
      k_swiglu<<<blocks(I, 256), 256, 0, st>>>(gu, h, nullptr, 1, I);
      matvec(wd[l], lay, h, tmp, nullptr, false, false);
      k_add<<<blocks(H, 256), 256, 0, st>>>(x, tmp, H);
    }
    finish_step();
  }

  void finish_step() {
    k_rmsnorm<<<1, 256, 0, st>>>(x, final_norm, xb, H, eps);
    matvec(embed, MatvecLayout::kWarpRow, xb, logits, nullptr, false, false);
    k_argmax<<<1, 1024, 0, st>>>(logits, V, tok, posd, hist, max_ctx + 1);
  }

  int launches(bool fused) const { return fused ? 5 * L + 4 : 12 * L + 4; }

  void launch_step(bool fused, bool use_graph, MatvecLayout lay) {
    if (!use_graph) {
      fused ? step_fused() : step_unfused(lay);
      CK(cudaGetLastError());
      return;
    }
    if (!graph_exec || graph_fused != int(fused) || graph_layout != int(lay)) {
      drop_graph();
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      fused ? step_fused() : step_unfused(lay);
      CK(cudaStreamEndCapture(st, &graph));
      CK(cudaGraphInstantiateWithFlags(&graph_exec, graph, 0));
      graph_fused = int(fused);
      graph_layout = int(lay);
    }
    CK(cudaGraphLaunch(graph_exec, st));
  }
  void drop_graph() {
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    graph_exec = nullptr;
    graph = nullptr;
  }

  void set_state(int token, int pos) { k_set_state<<<1, 1, 0, st>>>(tok, posd, token, pos); }

  // GEMM for T rows: custom INT8 tiles, or cuBLAS FP16 (xin_h must hold the
  // FP16 input then; beta = 1 accumulates into Y).
  void gemm(DMat& m, const float* xin, const __half* xin_h, float* Y, int T, bool accumulate,
            bool use_cublas) {
    if (use_cublas) {
      ensure_half(m);
      const float alpha = 1.0f, beta = accumulate ? 1.0f : 0.0f;
      // Row-major W [N x K] is column-major K x N; row-major X [T x K] is
      // column-major K x T; Y [T x N] row-major is column-major N x T = W X^T.
      CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m.rows, T, m.cols, &alpha, m.h, CUDA_R_16F,
                      m.cols, xin_h, CUDA_R_16F, m.cols, &beta, Y, CUDA_R_32F, m.rows,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
      k_gemm_q8<<<dim3(blocks(m.rows, GB), blocks(T, GB)), 256, 0, st>>>(m.q, m.s, xin, Y, T, m.rows,
                                                                         m.cols, accumulate);
    }
  }

  // One prefill chunk of T tokens already in toks[off..off+T) at position pos0.
  // logits_rows: 0 = none, 1 = last token into `logits`, T = every row into `out`.
  void prefill_chunk(int off, int T, int pos0, bool cublas, int logits_rows, float* out) {
    set_state(-1, pos0);
    k_embed<<<T, 256, 0, st>>>(toks + off, embed.q, embed.s, x, H);
    const float scale = 1.0f / sqrtf(float(hd));
    for (int l = 0; l < L; ++l) {
      if (cublas) {
        k_norm_cast<<<T, 256, 0, st>>>(x, xh, H, 1, eps);
        gemm(wqkv[l], nullptr, xh, qkv, T, false, true);
        k_bias_rope_kv<<<dim3(nh + 2 * nkv, T), hd, hd * sizeof(float), st>>>(
            qkv, nullptr, bqkv[l], rcos, rsin, posd, qb, kcl(l), vcl(l), nh, nkv, hd, max_ctx);
      } else {
        k_rinv<<<T, 256, 0, st>>>(x, rinv, H, eps);
        gemm(wqkv[l], x, nullptr, qkv, T, false, false);
        k_bias_rope_kv<<<dim3(nh + 2 * nkv, T), hd, hd * sizeof(float), st>>>(
            qkv, rinv, bqkv[l], rcos, rsin, posd, qb, kcl(l), vcl(l), nh, nkv, hd, max_ctx);
      }
      k_attention<<<dim3(nh, T), 256, attn_shm(), st>>>(qb, qdim, kcl(l), vcl(l), att, qdim, posd,
                                                         nh / nkv, hd, max_ctx, scale);
      if (cublas) {
        k_norm_cast<<<T, 256, 0, st>>>(att, xh, qdim, 0, eps);
        gemm(wo[l], nullptr, xh, x, T, true, true);
        k_norm_cast<<<T, 256, 0, st>>>(x, xh, H, 1, eps);
        gemm(wgu[l], nullptr, xh, gu, T, false, true);
        k_swiglu<<<blocks(size_t(T) * I, 256), 256, 0, st>>>(gu, h, nullptr, T, I);
        k_norm_cast<<<T, 256, 0, st>>>(h, hh, I, 0, eps);
        gemm(wd[l], nullptr, hh, x, T, true, true);
      } else {
        gemm(wo[l], att, nullptr, x, T, true, false);
        k_rinv<<<T, 256, 0, st>>>(x, rinv, H, eps);
        gemm(wgu[l], x, nullptr, gu, T, false, false);
        k_swiglu<<<blocks(size_t(T) * I, 256), 256, 0, st>>>(gu, h, rinv, T, I);
        gemm(wd[l], h, nullptr, x, T, true, false);
      }
    }
    if (logits_rows == 1) {
      k_rmsnorm<<<1, 256, 0, st>>>(x + static_cast<size_t>(T - 1) * H, final_norm, xb, H, eps);
      matvec(embed, MatvecLayout::kWarpRow, xb, logits, nullptr, false, false);
    } else if (logits_rows == T) {
      k_rmsnorm<<<T, 256, 0, st>>>(x, final_norm, xb, H, eps);
      gemm(embed, xb, nullptr, out, T, false, false);  // INT8 lm_head (logits for perplexity)
    }
    CK(cudaGetLastError());
  }
};

// ---------------------------------------------------------------- CudaModel

CudaModel::CudaModel(const std::string& path, const CudaOptions& opt) : p_(new Impl), opt_(opt) {
  Impl& m = *p_;
  CK(cudaSetDevice(opt.device));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, opt.device));
  device_name_ = prop.name;
  int clk_khz = 0, bus_bits = 0;
  cudaDeviceGetAttribute(&clk_khz, cudaDevAttrMemoryClockRate, opt.device);
  cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, opt.device);
  peak_gbs_ = 2.0 * clk_khz * 1e3 * (bus_bits / 8.0) / 1e9;

  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  Header hdr;
  std::memcpy(&hdr, buf.data(), sizeof(hdr));
  if (std::memcmp(hdr.magic, "LLME", 4) != 0 || hdr.version != 1)
    throw std::runtime_error("not an LLME v1 weights file");
  if (hdr.dtype != 1)
    throw std::runtime_error("the CUDA backend needs an all-INT8 export (--dtype int8, no --fp32-embed)");
  m.L = hdr.n_layers; m.H = hdr.hidden; m.I = hdr.inter; m.nh = hdr.n_heads;
  m.nkv = hdr.n_kv_heads; m.hd = hdr.head_dim; m.V = hdr.vocab; m.eps = hdr.eps;
  m.theta = hdr.rope_theta;
  vocab_ = m.V;
  m.qdim = m.nh * m.hd; m.kvdim = m.nkv * m.hd; m.qkvdim = m.qdim + 2 * m.kvdim;
  m.max_ctx = opt.max_ctx; m.max_chunk = opt.max_chunk;
  if (m.H % kG || m.I % kG || m.qdim % kG || m.hd % 2 || 256 % m.hd)
    throw std::runtime_error("unsupported shapes for the CUDA backend");
  if (m.max_ctx > 8192) throw std::runtime_error("max_ctx above 8192 needs a bigger shared-memory opt-in");

  size_t off = 64;
  auto take = [&](size_t bytes) {
    off = (off + 63) & ~size_t(63);
    if (off + bytes > buf.size()) throw std::runtime_error("weights file is truncated");
    const uint8_t* ptr = buf.data() + off;
    off += bytes;
    return ptr;
  };
  auto read_mat = [&](DMat& d, int rows, int cols, bool keep_host) {
    const size_t n = static_cast<size_t>(rows) * cols;
    const auto* q = reinterpret_cast<const int8_t*>(take(n));
    const auto* s = reinterpret_cast<const float*>(take(n / kG * sizeof(float)));
    d.rows = rows; d.cols = cols;
    d.q = m.upload(q, n);
    d.s = m.upload(s, n / kG);
    if (keep_host) { d.host_q.assign(q, q + n); d.host_s.assign(s, s + n / kG); }
  };
  m.bqkv.resize(m.L);
  m.wqkv.resize(m.L); m.wo.resize(m.L); m.wgu.resize(m.L); m.wd.resize(m.L);
  for (int l = 0; l < m.L; ++l) {
    m.bqkv[l] = m.upload(reinterpret_cast<const float*>(take(m.qkvdim * sizeof(float))), m.qkvdim);
    read_mat(m.wqkv[l], m.qkvdim, m.H, true);
    read_mat(m.wo[l], m.H, m.qdim, true);
    read_mat(m.wgu[l], 2 * m.I, m.H, true);
    read_mat(m.wd[l], m.H, m.I, true);
    decode_weight_bytes_ += size_t(m.qkvdim) * m.H * 5 / 4 + size_t(m.H) * m.qdim * 5 / 4 +
                            size_t(2) * m.I * m.H * 5 / 4 + size_t(m.H) * m.I * 5 / 4;
  }
  m.final_norm = m.upload(reinterpret_cast<const float*>(take(m.H * sizeof(float))), m.H);
  read_mat(m.embed, m.V, m.H, false);
  decode_weight_bytes_ += size_t(m.V) * m.H * 5 / 4;

  const int half = m.hd / 2;
  std::vector<float> c(static_cast<size_t>(m.max_ctx) * half), sn(c.size());
  for (int pos = 0; pos < m.max_ctx; ++pos)
    for (int i = 0; i < half; ++i) {
      const double ang = pos * std::pow(double(m.theta), -2.0 * i / m.hd);
      c[size_t(pos) * half + i] = float(std::cos(ang));
      sn[size_t(pos) * half + i] = float(std::sin(ang));
    }
  m.rcos = m.upload(c.data(), c.size());
  m.rsin = m.upload(sn.data(), sn.size());

  const size_t T = m.max_chunk;
  m.x = m.alloc<float>(T * m.H);
  m.xb = m.alloc<float>(T * m.H);
  m.qkv = m.alloc<float>(T * m.qkvdim);
  m.qb = m.alloc<float>(T * m.qdim);
  m.att = m.alloc<float>(T * m.qdim);
  m.tmp = m.alloc<float>(T * m.H);
  m.gu = m.alloc<float>(T * 2 * m.I);
  m.h = m.alloc<float>(T * m.I);
  m.rinv = m.alloc<float>(T);
  m.logits = m.alloc<float>(m.V);
  m.xh = m.alloc<__half>(T * std::max(m.H, m.qdim));
  m.hh = m.alloc<__half>(T * m.I);
  m.kc = m.alloc<float>(m.L * m.layer_kv());
  m.vc = m.alloc<float>(m.L * m.layer_kv());
  m.tok = m.alloc<int>(1);
  m.posd = m.alloc<int>(1);
  m.hist = m.alloc<int>(m.max_ctx + 1);
  m.toks = m.alloc<int>(m.max_ctx);

  CK(cudaStreamCreate(&m.st));
  CB(cublasCreate(&m.blas));
  CB(cublasSetStream(m.blas, m.st));
  CB(cublasSetMathMode(m.blas, CUBLAS_TENSOR_OP_MATH));
  const size_t attn = m.attn_shm();
  if (attn > 48 * 1024)
    CK(cudaFuncSetAttribute(k_attention, cudaFuncAttributeMaxDynamicSharedMemorySize, int(attn)));
  if (opt_.prefill_cublas)
    for (int l = 0; l < m.L; ++l) {
      m.ensure_half(m.wqkv[l]); m.ensure_half(m.wo[l]); m.ensure_half(m.wgu[l]); m.ensure_half(m.wd[l]);
    }
  if (opt_.layout == MatvecLayout::kThreadTiled) set_layout(opt_.layout);
  CK(cudaStreamSynchronize(m.st));
  device_bytes_ = m.bytes;
}

CudaModel::~CudaModel() {
  Impl& m = *p_;
  m.drop_graph();
  if (m.blas) cublasDestroy(m.blas);
  if (m.st) cudaStreamDestroy(m.st);
  for (void* a : m.allocs) cudaFree(a);
  delete p_;
}

void CudaModel::reset() { pos_ = 0; }

void CudaModel::set_fused(bool on) { opt_.fused = on; }
void CudaModel::set_graph(bool on) { opt_.graph = on; }
void CudaModel::set_prefill_cublas(bool on) { opt_.prefill_cublas = on; }
void CudaModel::set_layout(MatvecLayout l) {
  Impl& m = *p_;
  if (l == MatvecLayout::kThreadTiled)
    for (int i = 0; i < m.L; ++i) {
      m.ensure_tiled(m.wqkv[i]); m.ensure_tiled(m.wo[i]); m.ensure_tiled(m.wgu[i]); m.ensure_tiled(m.wd[i]);
    }
  opt_.layout = l;
  device_bytes_ = m.bytes;
}

int CudaModel::launches_per_token() const { return p_->launches(opt_.fused); }

const float* CudaModel::prefill(const int32_t* tokens, int n) {
  Impl& m = *p_;
  if (n < 1) throw std::invalid_argument("prefill: empty prompt");
  if (pos_ + n > m.max_ctx) throw std::runtime_error("context is full");
  CK(cudaMemcpyAsync(m.toks, tokens, n * sizeof(int), cudaMemcpyHostToDevice, m.st));
  for (int i = 0; i < n; i += m.max_chunk) {
    const int T = std::min(m.max_chunk, n - i);
    m.prefill_chunk(i, T, pos_ + i, opt_.prefill_cublas, i + T == n ? 1 : 0, nullptr);
  }
  pos_ += n;
  static thread_local std::vector<float> host;
  host.resize(m.V);
  CK(cudaMemcpyAsync(host.data(), m.logits, m.V * sizeof(float), cudaMemcpyDeviceToHost, m.st));
  CK(cudaStreamSynchronize(m.st));
  return host.data();
}

std::vector<float> CudaModel::prefill_all(const int32_t* tokens, int n) {
  Impl& m = *p_;
  if (pos_ + n > m.max_ctx) throw std::runtime_error("context is full");
  std::vector<float> out(static_cast<size_t>(n) * m.V);
  // lm_head output for a whole chunk is chunk x vocab floats; keep chunks small.
  const int chunk = std::min(m.max_chunk, 64);
  float* dlog = m.alloc<float>(static_cast<size_t>(chunk) * m.V);
  CK(cudaMemcpyAsync(m.toks, tokens, n * sizeof(int), cudaMemcpyHostToDevice, m.st));
  for (int i = 0; i < n; i += chunk) {
    const int T = std::min(chunk, n - i);
    m.prefill_chunk(i, T, pos_ + i, opt_.prefill_cublas, T, dlog);
    CK(cudaMemcpyAsync(out.data() + static_cast<size_t>(i) * m.V, dlog,
                       static_cast<size_t>(T) * m.V * sizeof(float), cudaMemcpyDeviceToHost, m.st));
  }
  CK(cudaStreamSynchronize(m.st));
  pos_ += n;
  cudaFree(dlog);
  m.allocs.pop_back();
  m.bytes -= static_cast<size_t>(chunk) * m.V * sizeof(float);
  return out;
}

const float* CudaModel::decode(int32_t token) {
  Impl& m = *p_;
  if (pos_ + 1 > m.max_ctx) throw std::runtime_error("context is full");
  m.set_state(token, pos_);
  m.launch_step(opt_.fused, opt_.graph, opt_.layout);
  static thread_local std::vector<float> host;
  host.resize(m.V);
  CK(cudaMemcpyAsync(host.data(), m.logits, m.V * sizeof(float), cudaMemcpyDeviceToHost, m.st));
  CK(cudaStreamSynchronize(m.st));
  pos_ += 1;
  return host.data();
}

std::vector<int32_t> CudaModel::generate_greedy(int32_t first, int n) {
  Impl& m = *p_;
  if (pos_ + n > m.max_ctx) throw std::runtime_error("context is full");
  const int pos0 = pos_;
  m.set_state(first, pos0);
  for (int i = 0; i < n; ++i) m.launch_step(opt_.fused, opt_.graph, opt_.layout);
  std::vector<int32_t> out(n);
  CK(cudaMemcpyAsync(out.data(), m.hist + pos0 + 1, n * sizeof(int), cudaMemcpyDeviceToHost, m.st));
  CK(cudaStreamSynchronize(m.st));
  pos_ += n;
  return out;
}

CudaTiming CudaModel::time_decode(int32_t first, int n, int runs) {
  Impl& m = *p_;
  if (pos_ + n > m.max_ctx) throw std::runtime_error("context is full");
  const int pos0 = pos_;
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  CudaTiming t;
  for (int r = -1; r < runs; ++r) {  // run -1 warms up (and captures the graph)
    m.set_state(first, pos0);
    CK(cudaEventRecord(a, m.st));
    for (int i = 0; i < n; ++i) m.launch_step(opt_.fused, opt_.graph, opt_.layout);
    CK(cudaEventRecord(b, m.st));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    if (r >= 0) t.ms.push_back(ms);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return t;  // cache rolled back: pos_ unchanged
}

CudaTiming CudaModel::time_prefill(const int32_t* tokens, int n, int runs) {
  Impl& m = *p_;
  if (n > m.max_ctx) throw std::runtime_error("context is full");
  CK(cudaMemcpyAsync(m.toks, tokens, n * sizeof(int), cudaMemcpyHostToDevice, m.st));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  CudaTiming t;
  for (int r = -1; r < runs; ++r) {
    CK(cudaEventRecord(a, m.st));
    for (int i = 0; i < n; i += m.max_chunk) {
      const int T = std::min(m.max_chunk, n - i);
      m.prefill_chunk(i, T, i, opt_.prefill_cublas, 0, nullptr);
    }
    CK(cudaEventRecord(b, m.st));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    if (r >= 0) t.ms.push_back(ms);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  pos_ = 0;
  return t;
}

double CudaModel::matvec_bandwidth_gbs(MatvecLayout layout, int iters, int runs) {
  Impl& m = *p_;
  if (layout == MatvecLayout::kThreadTiled) m.ensure_tiled(m.wgu[0]);
  DMat& w = m.wgu[0];
  const double bytes = double(w.rows) * w.cols * (1.0 + 4.0 / kG);
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  std::vector<double> gbs;
  for (int r = -1; r < runs; ++r) {
    CK(cudaEventRecord(a, m.st));
    for (int i = 0; i < iters; ++i) m.matvec(w, layout, m.xb, m.gu, nullptr, false, false);
    CK(cudaEventRecord(b, m.st));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    if (r >= 0) gbs.push_back(bytes * iters / (ms * 1e-3) / 1e9);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  std::sort(gbs.begin(), gbs.end());
  return gbs[gbs.size() / 2];
}

double CudaModel::copy_bandwidth_gbs(size_t bytes, int runs) {
  Impl& m = *p_;
  void *src = nullptr, *dst = nullptr;
  CK(cudaMalloc(&src, bytes));
  CK(cudaMalloc(&dst, bytes));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  std::vector<double> gbs;
  for (int r = -1; r < runs; ++r) {
    CK(cudaEventRecord(a, m.st));
    CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, m.st));
    CK(cudaEventRecord(b, m.st));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    if (r >= 0) gbs.push_back(2.0 * bytes / (ms * 1e-3) / 1e9);  // read + write
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  cudaFree(src);
  cudaFree(dst);
  std::sort(gbs.begin(), gbs.end());
  return gbs[gbs.size() / 2];
}

std::vector<float> CudaModel::test_matvec(int layer, MatvecLayout layout, const std::vector<float>& xv) {
  Impl& m = *p_;
  DMat& w = m.wgu.at(layer);
  if (static_cast<int>(xv.size()) != w.cols) throw std::invalid_argument("x has the wrong length");
  if (layout == MatvecLayout::kThreadTiled) m.ensure_tiled(w);
  CK(cudaMemcpyAsync(m.xb, xv.data(), xv.size() * sizeof(float), cudaMemcpyHostToDevice, m.st));
  m.matvec(w, layout, m.xb, m.gu, nullptr, false, false);
  CK(cudaGetLastError());
  std::vector<float> y(w.rows);
  CK(cudaMemcpyAsync(y.data(), m.gu, y.size() * sizeof(float), cudaMemcpyDeviceToHost, m.st));
  CK(cudaStreamSynchronize(m.st));
  return y;
}

}  // namespace lle
