// Qwen2-style decoder (Qwen2.5-0.5B-Instruct) running on the CPU kernels.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace lle {

struct Config {
  int n_layers = 0, hidden = 0, inter = 0, n_heads = 0, n_kv_heads = 0;
  int head_dim = 0, vocab = 0;
  float eps = 1e-6f, rope_theta = 1e6f;
};

// A weight matrix stored either as FP32 or as INT8 with per-group scales.
struct Mat {
  const float* f = nullptr;
  const int8_t* q = nullptr;
  const float* s = nullptr;
  int rows = 0, cols = 0;
};

struct Layer {
  const float* bqkv = nullptr;  // q/k/v bias
  Mat wqkv;  // [q; k; v] rows, input-norm gamma folded in
  Mat wo;
  Mat wgu;   // gate/up interleaved by row, post-norm gamma folded in
  Mat wd;
};

class Model {
 public:
  Model(const std::string& path, int threads, int max_ctx);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // Runs the prompt through the model starting at the current position and
  // returns the logits of its last token.
  const float* prefill(const int32_t* tokens, int n);
  // Runs one token at the current position and returns its logits.
  // Logits for every prompt position ([n x vocab]), for perplexity.
  std::vector<float> prefill_all(const int32_t* tokens, int n);
  const float* decode(int32_t token);
  void reset() { pos_ = 0; }

  // Speculative decoding support.
  // verify() runs n tokens at the current position in one chunk and writes
  // the greedy next token after each of them to out[0..n). n <= kMaxVerify.
  // The KV cache keeps all n tokens; truncate() drops the rejected ones.
  static constexpr int kMaxVerify = 16;
  void verify(const int32_t* tokens, int n, int32_t* out);
  // Greedy next token after running n tokens (prefill or decode), no logits copy.
  int32_t next_token(const int32_t* tokens, int n);
  // Roll the cache back to `pos` tokens. Positions after it are overwritten
  // by the next call, so nothing needs clearing.
  void truncate(int pos);

  int pos() const { return pos_; }
  bool quantized() const { return quantized_; }
  const Config& config() const { return cfg_; }
  size_t weight_bytes() const { return weight_bytes_; }

  // Kernel fusion switches, kept so the fused and unfused paths can be
  // benchmarked against each other.
  bool fuse_norm = true;    // RMSNorm folded into the following matmul
  bool fuse_swiglu = true;  // gate+up+SiLU*mul in one kernel (decode)
  // Few-token INT8 kernel for the verify step (off = tiled prefill GEMM),
  // kept switchable so the two can be benchmarked against each other.
  bool small_batch_kernel = true;
  bool trace = false; // keep the residual stream after every layer
  // trace_[layer] holds [n_tokens x hidden] from the last prefill/decode call.
  std::vector<std::vector<float>> trace_;

 private:
  void matvec(const Mat& m, const float* x, float* y, const float* bias) const;
  void matmat(const Mat& m, const float* X, float* Y, int T, const float* bias) const;
  void embed_row(int32_t token, float* out) const;
  void forward_chunk(const int32_t* tokens, int T, bool want_logits);

  Config cfg_;
  bool quantized_ = false;
  int max_ctx_ = 0;
  int pos_ = 0;
  int max_chunk_ = 256;

  void* map_ = nullptr;
  size_t map_size_ = 0;
  size_t weight_bytes_ = 0;

  std::vector<Layer> layers_;
  Mat embed_;
  const float* final_norm_ = nullptr;

  // One arena, allocated at load; nothing is allocated per token.
  std::vector<float> arena_;
  float *x_, *xb_, *qkv_, *att_, *tmp_, *h_, *gu_, *logits_, *rinv_;
  float *kcache_, *vcache_;
  float* all_logits_ = nullptr;
  std::vector<float> vlogits_;  // [kMaxVerify x vocab], allocated at load
  std::vector<float> rope_cos_, rope_sin_;  // [max_ctx x head_dim/2]
};

}  // namespace lle
