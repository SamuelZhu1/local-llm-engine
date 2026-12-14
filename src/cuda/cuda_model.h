// CUDA backend for the Qwen2 engine.
//
// Same LLME weights file and the same math as the CPU engine (src/model.cpp):
// INT8 weights with one FP32 scale per 64 values, RMSNorm gammas folded into
// the following matmul, rotate-half RoPE, grouped-query attention.
//
// Decode is memory bound, so it reads INT8 weights and dequantizes them in
// registers. Prefill is compute bound, so it can run either on a custom INT8
// tiled GEMM or on cuBLAS with FP16 weights on tensor cores, and the two are
// kept switchable so they can be timed against each other.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lle {

enum class MatvecLayout {
  kWarpRow = 0,     // one warp per row, row-major weights (coalesced)
  kThreadRow = 1,   // one thread per row, row-major weights (strided reads)
  kThreadTiled = 2  // one thread per row, 16-row tiled weights (coalesced)
};

struct CudaOptions {
  int device = 0;
  int max_ctx = 2048;
  int max_chunk = 512;        // prefill tokens per chunk
  bool fused = true;          // fused decode kernels (124 launches) vs one op per kernel
  bool graph = true;          // replay the fused decode step as a CUDA Graph
  bool prefill_cublas = true; // cuBLAS FP16 tensor cores (true) or custom INT8 GEMM (false)
  MatvecLayout layout = MatvecLayout::kWarpRow;
};

struct CudaTiming {
  std::vector<float> ms;  // one entry per timed run
};

class CudaModel {
 public:
  CudaModel(const std::string& path, const CudaOptions& opt = {});
  ~CudaModel();
  CudaModel(const CudaModel&) = delete;
  CudaModel& operator=(const CudaModel&) = delete;

  // Same contract as lle::Model.
  const float* prefill(const int32_t* tokens, int n);
  const float* decode(int32_t token);
  std::vector<float> prefill_all(const int32_t* tokens, int n);
  void reset();
  int pos() const { return pos_; }

  // Greedy generation that keeps the token on the device: each step's argmax
  // feeds the next step's embedding, so nothing is copied per token.
  // Starts from `first` at the current position; returns n new tokens.
  std::vector<int32_t> generate_greedy(int32_t first, int n);

  // CUDA-event timing. time_decode: n greedy steps after the current
  // position, `runs` times (the cache is rolled back between runs).
  CudaTiming time_decode(int32_t first, int n, int runs);
  // Prefill of n tokens from position 0, `runs` times.
  CudaTiming time_prefill(const int32_t* tokens, int n, int runs);
  // Decode-path matvec on one layer's gate/up weights with the given layout:
  // returns GB/s of weight bytes read, median of `runs` timings of `iters` calls.
  double matvec_bandwidth_gbs(MatvecLayout layout, int iters = 200, int runs = 5);
  // Device-to-device copy bandwidth (practical memory peak) and the
  // theoretical peak from the memory clock and bus width.
  double copy_bandwidth_gbs(size_t bytes = size_t(256) << 20, int runs = 10);
  double peak_bandwidth_gbs() const { return peak_gbs_; }

  void set_fused(bool on);
  void set_graph(bool on);
  void set_prefill_cublas(bool on);
  void set_layout(MatvecLayout l);
  bool fused() const { return opt_.fused; }
  bool graph() const { return opt_.graph; }
  bool prefill_cublas() const { return opt_.prefill_cublas; }
  MatvecLayout layout() const { return opt_.layout; }

  int launches_per_token() const;
  std::string device_name() const { return device_name_; }
  int vocab() const { return vocab_; }
  size_t device_bytes() const { return device_bytes_; }
  size_t decode_weight_bytes() const { return decode_weight_bytes_; }

  // Kernel test hooks: run one decode matvec (y = W x, no bias) on layer l's
  // gate/up matrix with the given layout and return y.
  std::vector<float> test_matvec(int layer, MatvecLayout layout, const std::vector<float>& x);

 private:
  struct Impl;
  Impl* p_;
  CudaOptions opt_;
  int pos_ = 0;
  int vocab_ = 0;
  double peak_gbs_ = 0;
  size_t device_bytes_ = 0;
  size_t decode_weight_bytes_ = 0;
  std::string device_name_;
};

}  // namespace lle
