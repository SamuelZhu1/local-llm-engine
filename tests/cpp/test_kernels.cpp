// Each AVX2 kernel against a plain scalar loop, on sizes that are not
// multiples of the SIMD width, tile size or chunk size.
#include <gtest/gtest.h>
#include <omp.h>

#include <cmath>
#include <random>
#include <vector>

#include "kernels.h"

using namespace lle;

namespace {

std::vector<float> randn(size_t n, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> d(0.0f, 1.0f);
  std::vector<float> v(n);
  for (auto& x : v) x = d(g);
  return v;
}

void quantize(const std::vector<float>& w, int rows, int cols,
              std::vector<int8_t>& q, std::vector<float>& s) {
  q.resize(w.size());
  s.resize(w.size() / kGroup);
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < cols / kGroup; ++g) {
      float mx = 0;
      for (int k = 0; k < kGroup; ++k) mx = std::max(mx, std::fabs(w[r * cols + g * kGroup + k]));
      const float sc = mx / 127.0f;
      s[r * (cols / kGroup) + g] = sc;
      for (int k = 0; k < kGroup; ++k) {
        const float v = sc == 0 ? 0 : std::nearbyint(w[r * cols + g * kGroup + k] / sc);
        q[r * cols + g * kGroup + k] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, v)));
      }
    }
}

float dq_dot(const std::vector<int8_t>& q, const std::vector<float>& s,
             const float* x, int r, int cols) {
  double acc = 0;
  for (int k = 0; k < cols; ++k)
    acc += double(q[r * cols + k]) * s[r * (cols / kGroup) + k / kGroup] * x[k];
  return static_cast<float>(acc);
}

}  // namespace

TEST(Gemv, F32MatchesScalarOnOddSizes) {
  const int rows = 7, cols = 37;
  auto W = randn(rows * cols, 1), x = randn(cols, 2), b = randn(rows, 3);
  std::vector<float> y(rows);
  gemv_f32(W.data(), x.data(), y.data(), rows, cols, b.data());
  for (int r = 0; r < rows; ++r) {
    double ref = b[r];
    for (int k = 0; k < cols; ++k) ref += double(W[r * cols + k]) * x[k];
    EXPECT_NEAR(y[r], ref, 1e-4);
  }
}

TEST(Gemv, Q8MatchesDequantizedScalar) {
  const int rows = 5, cols = 3 * kGroup;
  auto W = randn(rows * cols, 4), x = randn(cols, 5);
  std::vector<int8_t> q;
  std::vector<float> s, y(rows);
  quantize(W, rows, cols, q, s);
  gemv_q8(q.data(), s.data(), x.data(), y.data(), rows, cols);
  for (int r = 0; r < rows; ++r) EXPECT_NEAR(y[r], dq_dot(q, s, x.data(), r, cols), 1e-4);
}

TEST(Gemv, AllZeroGroupGivesZeroNotNan) {
  const int rows = 2, cols = kGroup;
  std::vector<float> W(rows * cols, 0.0f), x = randn(cols, 6), y(rows);
  std::vector<int8_t> q;
  std::vector<float> s;
  quantize(W, rows, cols, q, s);
  gemv_q8(q.data(), s.data(), x.data(), y.data(), rows, cols);
  EXPECT_EQ(y[0], 0.0f);
  EXPECT_EQ(y[1], 0.0f);
}

TEST(Gemv, SameResultWithOneOrFourThreads) {
  const int rows = 300, cols = 4 * kGroup;
  auto W = randn(rows * cols, 7), x = randn(cols, 8);
  std::vector<int8_t> q;
  std::vector<float> s, y1(rows), y4(rows);
  quantize(W, rows, cols, q, s);
  omp_set_num_threads(1);
  gemv_q8(q.data(), s.data(), x.data(), y1.data(), rows, cols);
  omp_set_num_threads(4);
  gemv_q8(q.data(), s.data(), x.data(), y4.data(), rows, cols);
  EXPECT_EQ(y1, y4);  // each row is reduced by one thread in a fixed order
}

TEST(Gemm, Q8MatchesGemvPerToken) {
  // rows not a multiple of the 32-row tile, cols not a multiple of the 256 chunk
  const int T = 5, rows = 70, cols = 5 * kGroup;
  auto W = randn(rows * cols, 9), X = randn(T * cols, 10), b = randn(rows, 11);
  std::vector<int8_t> q;
  std::vector<float> s, Y(T * rows), y(rows);
  quantize(W, rows, cols, q, s);
  gemm_q8(q.data(), s.data(), X.data(), Y.data(), T, rows, cols, b.data());
  for (int t = 0; t < T; ++t) {
    gemv_q8(q.data(), s.data(), X.data() + t * cols, y.data(), rows, cols, b.data());
    for (int r = 0; r < rows; ++r) EXPECT_NEAR(Y[t * rows + r], y[r], 1e-3);
  }
}

TEST(Gemm, F32MatchesGemvPerToken) {
  const int T = 3, rows = 33, cols = 300;
  auto W = randn(rows * cols, 12), X = randn(T * cols, 13);
  std::vector<float> Y(T * rows), y(rows);
  gemm_f32(W.data(), X.data(), Y.data(), T, rows, cols);
  for (int t = 0; t < T; ++t) {
    gemv_f32(W.data(), X.data() + t * cols, y.data(), rows, cols);
    for (int r = 0; r < rows; ++r) EXPECT_NEAR(Y[t * rows + r], y[r], 1e-3);
  }
}

TEST(Fusion, RmsnormGemvEqualsNormThenGemv) {
  const int rows = 40, cols = 2 * kGroup;
  auto W = randn(rows * cols, 14), x = randn(cols, 15), b = randn(rows, 16);
  std::vector<int8_t> q;
  std::vector<float> s, fused(rows), xn(cols), unfused(rows);
  quantize(W, rows, cols, q, s);
  rmsnorm_gemv_q8(x.data(), q.data(), s.data(), b.data(), fused.data(), rows, cols, 1e-6f);
  rmsnorm(x.data(), nullptr, xn.data(), cols, 1e-6f);
  gemv_q8(q.data(), s.data(), xn.data(), unfused.data(), rows, cols, b.data());
  for (int r = 0; r < rows; ++r) EXPECT_NEAR(fused[r], unfused[r], 1e-4);
}

TEST(Fusion, SwigluEqualsSeparateGateUpAndCombine) {
  const int inter = 24, cols = 2 * kGroup;
  auto W = randn(2 * inter * cols, 17), x = randn(cols, 18);
  std::vector<int8_t> q;
  std::vector<float> s, h(inter), xn(cols), gu(2 * inter), g(inter), u(inter), ref(inter);
  quantize(W, 2 * inter, cols, q, s);
  rmsnorm_swiglu_q8(x.data(), q.data(), s.data(), h.data(), inter, cols, 1e-6f);
  rmsnorm(x.data(), nullptr, xn.data(), cols, 1e-6f);
  gemv_q8(q.data(), s.data(), xn.data(), gu.data(), 2 * inter, cols);
  for (int i = 0; i < inter; ++i) { g[i] = gu[2 * i]; u[i] = gu[2 * i + 1]; }
  swiglu_combine(g.data(), u.data(), ref.data(), inter);
  for (int i = 0; i < inter; ++i) EXPECT_NEAR(h[i], ref[i], 1e-4);
}

TEST(Attention, OnlineSoftmaxMatchesTwoPass) {
  const int n = 37, hd = 64;
  auto q = randn(hd, 19), k = randn(n * hd, 20), v = randn(n * hd, 21);
  std::vector<float> out(hd);
  const float scale = 0.125f;
  attention_online(q.data(), k.data(), v.data(), n, hd, hd, scale, out.data());
  std::vector<double> p(n);
  double mx = -1e30, sum = 0;
  for (int t = 0; t < n; ++t) {
    double s = 0;
    for (int d = 0; d < hd; ++d) s += double(q[d]) * k[t * hd + d];
    p[t] = s * scale;
    mx = std::max(mx, p[t]);
  }
  for (int t = 0; t < n; ++t) sum += (p[t] = std::exp(p[t] - mx));
  for (int d = 0; d < hd; ++d) {
    double ref = 0;
    for (int t = 0; t < n; ++t) ref += p[t] / sum * v[t * hd + d];
    EXPECT_NEAR(out[d], ref, 1e-5);
  }
}

TEST(Rope, RotateHalfMatchesScalar) {
  const int hd = 64, half = hd / 2;
  auto v = randn(hd, 22);
  std::vector<float> c(half), s(half), out = v;
  for (int i = 0; i < half; ++i) { c[i] = std::cos(0.1f * i); s[i] = std::sin(0.1f * i); }
  rope_inplace(out.data(), hd, c.data(), s.data());
  for (int i = 0; i < half; ++i) {
    EXPECT_NEAR(out[i], v[i] * c[i] - v[i + half] * s[i], 1e-6);
    EXPECT_NEAR(out[i + half], v[i + half] * c[i] + v[i] * s[i], 1e-6);
  }
}
