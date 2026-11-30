#include "kernels.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>

namespace lle {

namespace {

inline float hsum(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(lo);
  __m128 sums = _mm_add_ps(lo, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

// FP32 dot product with four independent accumulators so the FMA latency
// is hidden; scalar tail for lengths that are not a multiple of 32.
inline float dot_f32(const float* a, const float* b, int n) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
  }
  for (; i + 8 <= n; i += 8)
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  float s = hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

// 16 int8 weights -> two vectors of 8 floats.
inline void widen16(const int8_t* p, __m256& lo, __m256& hi) {
  __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
  hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
}

// Dot product of one INT8 row with an FP32 vector. Each group of 64 weights
// is widened to float in registers, multiplied by x, and the group sum is
// scaled once. Full-precision weights never exist in memory.
inline float dot_q8(const int8_t* q, const float* scales, const float* x,
                    int cols) {
  __m256 total = _mm256_setzero_ps();
  const int groups = cols / kGroup;
  for (int g = 0; g < groups; ++g) {
    const int8_t* qg = q + g * kGroup;
    const float* xg = x + g * kGroup;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (int k = 0; k < kGroup; k += 16) {
      __m256 lo, hi;
      widen16(qg + k, lo, hi);
      a0 = _mm256_fmadd_ps(lo, _mm256_loadu_ps(xg + k), a0);
      a1 = _mm256_fmadd_ps(hi, _mm256_loadu_ps(xg + k + 8), a1);
    }
    total = _mm256_fmadd_ps(_mm256_add_ps(a0, a1), _mm256_set1_ps(scales[g]), total);
  }
  return hsum(total);
}

inline float silu(float v) { return v / (1.0f + std::exp(-v)); }

}  // namespace

float inv_rms(const float* x, int n, float eps) {
  float ss = dot_f32(x, x, n);
  return 1.0f / std::sqrt(ss / n + eps);
}

void gemv_f32(const float* W, const float* x, float* y, int rows, int cols,
              const float* bias) {
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    float v = dot_f32(W + static_cast<size_t>(r) * cols, x, cols);
    y[r] = bias ? v + bias[r] : v;
  }
}

void gemv_q8(const int8_t* Wq, const float* scales, const float* x, float* y,
             int rows, int cols, const float* bias) {
  const int gpr = cols / kGroup;
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    float v = dot_q8(Wq + static_cast<size_t>(r) * cols,
                     scales + static_cast<size_t>(r) * gpr, x, cols);
    y[r] = bias ? v + bias[r] : v;
  }
}

void rmsnorm_gemv_f32(const float* x, const float* W, const float* bias,
                      float* y, int rows, int cols, float eps) {
  const float s = inv_rms(x, cols, eps);
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    float v = dot_f32(W + static_cast<size_t>(r) * cols, x, cols) * s;
    y[r] = bias ? v + bias[r] : v;
  }
}

void rmsnorm_gemv_q8(const float* x, const int8_t* Wq, const float* scales,
                     const float* bias, float* y, int rows, int cols,
                     float eps) {
  const float s = inv_rms(x, cols, eps);
  const int gpr = cols / kGroup;
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    float v = dot_q8(Wq + static_cast<size_t>(r) * cols,
                     scales + static_cast<size_t>(r) * gpr, x, cols) * s;
    y[r] = bias ? v + bias[r] : v;
  }
}

void rmsnorm_swiglu_f32(const float* x, const float* Wgu, float* h, int inter,
                        int cols, float eps) {
  const float s = inv_rms(x, cols, eps);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < inter; ++i) {
    const float* wg = Wgu + static_cast<size_t>(2 * i) * cols;
    float g = dot_f32(wg, x, cols) * s;
    float u = dot_f32(wg + cols, x, cols) * s;
    h[i] = silu(g) * u;
  }
}

void rmsnorm_swiglu_q8(const float* x, const int8_t* Wgu, const float* scales,
                       float* h, int inter, int cols, float eps) {
  const float s = inv_rms(x, cols, eps);
  const int gpr = cols / kGroup;
#pragma omp parallel for schedule(static)
  for (int i = 0; i < inter; ++i) {
    const size_t rg = static_cast<size_t>(2 * i);
    float g = dot_q8(Wgu + rg * cols, scales + rg * gpr, x, cols) * s;
    float u = dot_q8(Wgu + (rg + 1) * cols, scales + (rg + 1) * gpr, x, cols) * s;
    h[i] = silu(g) * u;
  }
}

void rmsnorm(const float* x, const float* gamma, float* out, int n, float eps) {
  const float s = inv_rms(x, n, eps);
  if (gamma) {
    for (int i = 0; i < n; ++i) out[i] = x[i] * s * gamma[i];
  } else {
    for (int i = 0; i < n; ++i) out[i] = x[i] * s;
  }
}

void swiglu_combine(const float* gate, const float* up, float* h, int n) {
  for (int i = 0; i < n; ++i) h[i] = silu(gate[i]) * up[i];
}

// ---- GEMM (prefill) ----
// Rows are processed in tiles of 32 and the reduction dimension in chunks of
// 256. For INT8, each 32 x 256 weight tile is dequantized once into a 32 KB
// buffer that stays in L1/L2 and is reused for every token in the prompt.
namespace {
constexpr int kTileRows = 32;
constexpr int kChunk = 256;
}  // namespace

void gemm_f32(const float* W, const float* X, float* Y, int T, int rows,
              int cols, const float* bias) {
  const int tiles = (rows + kTileRows - 1) / kTileRows;
#pragma omp parallel for schedule(static)
  for (int tile = 0; tile < tiles; ++tile) {
    const int r0 = tile * kTileRows;
    const int r1 = std::min(rows, r0 + kTileRows);
    for (int t = 0; t < T; ++t)
      for (int r = r0; r < r1; ++r)
        Y[static_cast<size_t>(t) * rows + r] = bias ? bias[r] : 0.0f;
    for (int k0 = 0; k0 < cols; k0 += kChunk) {
      const int kn = std::min(kChunk, cols - k0);
      for (int t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * cols + k0;
        float* yt = Y + static_cast<size_t>(t) * rows;
        for (int r = r0; r < r1; ++r)
          yt[r] += dot_f32(W + static_cast<size_t>(r) * cols + k0, xt, kn);
      }
    }
  }
}

void gemm_q8(const int8_t* Wq, const float* scales, const float* X, float* Y,
             int T, int rows, int cols, const float* bias) {
  const int tiles = (rows + kTileRows - 1) / kTileRows;
  const int gpr = cols / kGroup;
#pragma omp parallel
  {
    alignas(64) float buf[kTileRows * kChunk];
#pragma omp for schedule(static)
    for (int tile = 0; tile < tiles; ++tile) {
      const int r0 = tile * kTileRows;
      const int r1 = std::min(rows, r0 + kTileRows);
      for (int t = 0; t < T; ++t)
        for (int r = r0; r < r1; ++r)
          Y[static_cast<size_t>(t) * rows + r] = bias ? bias[r] : 0.0f;
      for (int k0 = 0; k0 < cols; k0 += kChunk) {
        const int kn = std::min(kChunk, cols - k0);  // multiple of kGroup
        for (int r = r0; r < r1; ++r) {
          const int8_t* q = Wq + static_cast<size_t>(r) * cols + k0;
          const float* sc = scales + static_cast<size_t>(r) * gpr + k0 / kGroup;
          float* dst = buf + (r - r0) * kChunk;
          for (int g = 0; g < kn / kGroup; ++g) {
            const __m256 s = _mm256_set1_ps(sc[g]);
            for (int k = 0; k < kGroup; k += 16) {
              __m256 lo, hi;
              widen16(q + g * kGroup + k, lo, hi);
              _mm256_storeu_ps(dst + g * kGroup + k, _mm256_mul_ps(lo, s));
              _mm256_storeu_ps(dst + g * kGroup + k + 8, _mm256_mul_ps(hi, s));
            }
          }
        }
        for (int t = 0; t < T; ++t) {
          const float* xt = X + static_cast<size_t>(t) * cols + k0;
          float* yt = Y + static_cast<size_t>(t) * rows;
          for (int r = r0; r < r1; ++r)
            yt[r] += dot_f32(buf + (r - r0) * kChunk, xt, kn);
        }
      }
    }
  }
}

// ---- attention ----
void rope_inplace(float* v, int head_dim, const float* cos, const float* sin) {
  const int half = head_dim / 2;
  for (int i = 0; i < half; ++i) {
    const float a = v[i], b = v[i + half];
    v[i] = a * cos[i] - b * sin[i];
    v[i + half] = b * cos[i] + a * sin[i];
  }
}

void attention_online(const float* q, const float* k, const float* v, int n,
                      int head_dim, int kv_stride, float scale, float* out) {
  // Running max m, running denominator l and accumulator acc: when a new
  // score raises the max, the old accumulator is rescaled by exp(m_old - m).
  float m = -INFINITY, l = 0.0f;
  for (int d = 0; d < head_dim; ++d) out[d] = 0.0f;
  for (int t = 0; t < n; ++t) {
    const float* kt = k + static_cast<size_t>(t) * kv_stride;
    const float* vt = v + static_cast<size_t>(t) * kv_stride;
    const float s = dot_f32(q, kt, head_dim) * scale;
    const float m_new = std::max(m, s);
    const float c = std::exp(m - m_new);
    const float p = std::exp(s - m_new);
    l = l * c + p;
    const __m256 vc = _mm256_set1_ps(c), vp = _mm256_set1_ps(p);
    int d = 0;
    for (; d + 8 <= head_dim; d += 8) {
      __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(out + d), vc);
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(vt + d), vp, acc);
      _mm256_storeu_ps(out + d, acc);
    }
    for (; d < head_dim; ++d) out[d] = out[d] * c + vt[d] * p;
    m = m_new;
  }
  const float inv = 1.0f / l;
  for (int d = 0; d < head_dim; ++d) out[d] *= inv;
}

}  // namespace lle
