// CPU kernels for the inference engine.
// All matrices are row-major [rows x cols]. INT8 weights are quantized
// symmetrically in groups of kGroup consecutive values along a row, with one
// float scale per group: w ~= q * scale.
#pragma once
#include <cstddef>
#include <cstdint>

namespace lle {

constexpr int kGroup = 64;

// ---- matrix-vector (decode path) ----
// y[r] = dot(W[r], x) (+ bias[r]) for r in [0, rows)
void gemv_f32(const float* W, const float* x, float* y, int rows, int cols,
              const float* bias = nullptr);
// INT8 weights, dequantized inside the dot product. cols % kGroup == 0.
void gemv_q8(const int8_t* Wq, const float* scales, const float* x, float* y,
             int rows, int cols, const float* bias = nullptr);

// ---- fused RMSNorm + matvec ----
// The norm's gamma is folded into W at export time, so
// y = (W . x) * inv_rms(x) + bias. The normalised vector is never written.
void rmsnorm_gemv_f32(const float* x, const float* W, const float* bias,
                      float* y, int rows, int cols, float eps);
void rmsnorm_gemv_q8(const float* x, const int8_t* Wq, const float* scales,
                     const float* bias, float* y, int rows, int cols, float eps);

// ---- fused RMSNorm + SwiGLU (gate and up computed in one pass) ----
// Wgu holds gate row i at 2i and up row i at 2i+1 (interleaved), gamma folded.
// h[i] = silu(gate_i) * up_i, with gate/up scaled by inv_rms(x).
void rmsnorm_swiglu_f32(const float* x, const float* Wgu, float* h, int inter,
                        int cols, float eps);
void rmsnorm_swiglu_q8(const float* x, const int8_t* Wgu, const float* scales,
                       float* h, int inter, int cols, float eps);

// ---- unfused building blocks (used for the fusion comparison) ----
void rmsnorm(const float* x, const float* gamma, float* out, int n, float eps);
void swiglu_combine(const float* gate, const float* up, float* h, int n);

// ---- matrix-matrix (prefill path) ----
// Y[t][r] = dot(W[r], X[t]) (+ bias[r]); X is [T x cols], Y is [T x rows].
void gemm_f32(const float* W, const float* X, float* Y, int T, int rows,
              int cols, const float* bias = nullptr);
void gemm_q8(const int8_t* Wq, const float* scales, const float* X, float* Y,
             int T, int rows, int cols, const float* bias = nullptr);

// Same result as gemm_q8 for a few tokens (speculative decoding verify):
// weights are widened in registers and reused across up to 4 tokens at once.
constexpr int kSmallBatch = 16;
extern bool use_avx512;  // AVX-512 path when built with LLE_AVX512
extern int small_block;  // tokens per register block (1 to 4); 0 = pick by T
void gemm_q8_small(const int8_t* Wq, const float* scales, const float* X,
                   float* Y, int T, int rows, int cols,
                   const float* bias = nullptr);

// ---- attention ----
// RoPE (rotate-half layout, as in Qwen2/Llama) on one head vector in place.
void rope_inplace(float* v, int head_dim, const float* cos, const float* sin);
// Single-query attention over positions [0, n) with online softmax.
// k and v point at [n x head_dim] rows with stride kv_stride floats.
void attention_online(const float* q, const float* k, const float* v,
                      int n, int head_dim, int kv_stride, float scale,
                      float* out);

float inv_rms(const float* x, int n, float eps);

}  // namespace lle
