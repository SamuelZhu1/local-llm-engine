#include "model.h"

#include <omp.h>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "kernels.h"

namespace lle {

namespace {

struct Header {
  char magic[4];
  uint32_t version, dtype, n_layers, hidden, inter, n_heads, n_kv_heads,
      head_dim, vocab;
  float eps, rope_theta;
};

class Reader {
 public:
  Reader(const uint8_t* base, size_t size) : base_(base), size_(size) {}
  template <typename T>
  const T* take(size_t count) {
    off_ = (off_ + 63) & ~size_t(63);
    const size_t bytes = count * sizeof(T);
    if (off_ + bytes > size_) throw std::runtime_error("weights file is truncated");
    const T* p = reinterpret_cast<const T*>(base_ + off_);
    off_ += bytes;
    return p;
  }
  void seek(size_t off) { off_ = off; }

 private:
  const uint8_t* base_;
  size_t size_, off_ = 0;
};

Mat read_mat(Reader& rd, bool q8, int rows, int cols) {
  Mat m;
  m.rows = rows;
  m.cols = cols;
  const size_t n = static_cast<size_t>(rows) * cols;
  if (q8) {
    m.q = rd.take<int8_t>(n);
    m.s = rd.take<float>(n / kGroup);
  } else {
    m.f = rd.take<float>(n);
  }
  return m;
}

}  // namespace

Model::Model(const std::string& path, int threads, int max_ctx)
    : max_ctx_(max_ctx) {
  if (threads > 0) omp_set_num_threads(threads);

#ifdef _WIN32
  HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
  LARGE_INTEGER size;
  GetFileSizeEx(file, &size);
  map_size_ = static_cast<size_t>(size.QuadPart);
  HANDLE mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  map_ = mapping ? MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) : nullptr;
  if (mapping) CloseHandle(mapping);  // the view keeps the mapping alive
  CloseHandle(file);
  if (!map_) throw std::runtime_error("MapViewOfFile failed");
#else
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st;
  fstat(fd, &st);
  map_size_ = static_cast<size_t>(st.st_size);
  map_ = mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map_ == MAP_FAILED) throw std::runtime_error("mmap failed");
#endif

  const auto* base = static_cast<const uint8_t*>(map_);
  Header h;
  std::memcpy(&h, base, sizeof(h));
  if (std::memcmp(h.magic, "LLME", 4) != 0 || h.version != 1)
    throw std::runtime_error("not an LLME v1 weights file");
  // dtype 0: all FP32. 1: all INT8. 2: INT8 layers, FP32 embedding/lm_head.
  quantized_ = h.dtype == 1 || h.dtype == 2;
  const bool q8_embed = h.dtype == 1;
  cfg_ = {static_cast<int>(h.n_layers), static_cast<int>(h.hidden),
          static_cast<int>(h.inter),    static_cast<int>(h.n_heads),
          static_cast<int>(h.n_kv_heads), static_cast<int>(h.head_dim),
          static_cast<int>(h.vocab),    h.eps, h.rope_theta};
  weight_bytes_ = map_size_ - 64;

  const int H = cfg_.hidden, I = cfg_.inter;
  const int qdim = cfg_.n_heads * cfg_.head_dim;
  const int kvdim = cfg_.n_kv_heads * cfg_.head_dim;
  Reader rd(base, map_size_);
  rd.seek(64);
  layers_.resize(cfg_.n_layers);
  for (auto& L : layers_) {
    L.bqkv = rd.take<float>(qdim + 2 * kvdim);
    L.wqkv = read_mat(rd, quantized_, qdim + 2 * kvdim, H);
    L.wo = read_mat(rd, quantized_, H, qdim);
    L.wgu = read_mat(rd, quantized_, 2 * I, H);
    L.wd = read_mat(rd, quantized_, H, I);
  }
  final_norm_ = rd.take<float>(H);
  embed_ = read_mat(rd, q8_embed, cfg_.vocab, H);

  // Arena: activations for one prefill chunk, logits and the KV cache.
  const size_t T = max_chunk_;
  const size_t kv = static_cast<size_t>(cfg_.n_layers) * cfg_.n_kv_heads *
                    max_ctx_ * cfg_.head_dim;
  const size_t sizes[] = {T * H,       T * H,     T * (qdim + 2 * kvdim),
                          T * qdim,    T * H,     T * I,
                          T * 2 * I,   static_cast<size_t>(cfg_.vocab),
                          T,           kv,        kv};
  size_t total = 0;
  for (size_t s : sizes) total += (s + 15) & ~size_t(15);
  arena_.assign(total, 0.0f);
  float* p = arena_.data();
  float** slots[] = {&x_, &xb_, &qkv_, &att_, &tmp_, &h_,
                     &gu_, &logits_, &rinv_, &kcache_, &vcache_};
  for (int i = 0; i < 11; ++i) {
    *slots[i] = p;
    p += (sizes[i] + 15) & ~size_t(15);
  }

  vlogits_.assign(static_cast<size_t>(kMaxVerify) * cfg_.vocab, 0.0f);

  // RoPE tables (rotate-half layout).
  const int half = cfg_.head_dim / 2;
  rope_cos_.resize(static_cast<size_t>(max_ctx_) * half);
  rope_sin_.resize(rope_cos_.size());
  for (int pos = 0; pos < max_ctx_; ++pos)
    for (int i = 0; i < half; ++i) {
      const double freq = std::pow(static_cast<double>(cfg_.rope_theta),
                                   -2.0 * i / cfg_.head_dim);
      const double ang = pos * freq;
      rope_cos_[static_cast<size_t>(pos) * half + i] = static_cast<float>(std::cos(ang));
      rope_sin_[static_cast<size_t>(pos) * half + i] = static_cast<float>(std::sin(ang));
    }
}

Model::~Model() {
#ifdef _WIN32
  if (map_) UnmapViewOfFile(map_);
#else
  if (map_) munmap(map_, map_size_);
#endif
}

void Model::matvec(const Mat& m, const float* x, float* y,
                   const float* bias) const {
  if (m.q) gemv_q8(m.q, m.s, x, y, m.rows, m.cols, bias);
  else gemv_f32(m.f, x, y, m.rows, m.cols, bias);
}

void Model::matmat(const Mat& m, const float* X, float* Y, int T,
                   const float* bias) const {
  if (T == 1) return matvec(m, X, Y, bias);
  if (m.q && small_batch_kernel && T <= kSmallBatch)
    return gemm_q8_small(m.q, m.s, X, Y, T, m.rows, m.cols, bias);
  if (m.q) gemm_q8(m.q, m.s, X, Y, T, m.rows, m.cols, bias);
  else gemm_f32(m.f, X, Y, T, m.rows, m.cols, bias);
}

void Model::embed_row(int32_t token, float* out) const {
  const int H = cfg_.hidden;
  if (token < 0 || token >= cfg_.vocab) throw std::out_of_range("token id");
  if (embed_.q) {
    const int8_t* q = embed_.q + static_cast<size_t>(token) * H;
    const float* s = embed_.s + static_cast<size_t>(token) * (H / kGroup);
    for (int i = 0; i < H; ++i) out[i] = q[i] * s[i / kGroup];
  } else {
    std::memcpy(out, embed_.f + static_cast<size_t>(token) * H, H * sizeof(float));
  }
}

const float* Model::prefill(const int32_t* tokens, int n) {
  if (pos_ + n > max_ctx_) throw std::runtime_error("context is full");
  if (trace) trace_.assign(cfg_.n_layers, {});
  for (int i = 0; i < n; i += max_chunk_) {
    const int T = std::min(max_chunk_, n - i);
    forward_chunk(tokens + i, T, i + T == n);
  }
  return logits_;
}

std::vector<float> Model::prefill_all(const int32_t* tokens, int n) {
  if (pos_ + n > max_ctx_) throw std::runtime_error("context is full");
  if (trace) trace_.assign(cfg_.n_layers, {});
  std::vector<float> out(static_cast<size_t>(n) * cfg_.vocab);
  for (int i = 0; i < n; i += max_chunk_) {
    const int T = std::min(max_chunk_, n - i);
    all_logits_ = out.data() + static_cast<size_t>(i) * cfg_.vocab;
    forward_chunk(tokens + i, T, false);
  }
  all_logits_ = nullptr;
  return out;
}

const float* Model::decode(int32_t token) {
  return prefill(&token, 1);
}

namespace {
int32_t argmax_row(const float* v, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i)
    if (v[i] > v[best]) best = i;
  return best;
}
}  // namespace

int32_t Model::next_token(const int32_t* tokens, int n) {
  return argmax_row(prefill(tokens, n), cfg_.vocab);
}

void Model::verify(const int32_t* tokens, int n, int32_t* out) {
  if (n < 1 || n > kMaxVerify) throw std::invalid_argument("verify: 1 <= n <= kMaxVerify");
  if (pos_ + n > max_ctx_) throw std::runtime_error("context is full");
  if (trace) trace_.assign(cfg_.n_layers, {});
  if (n == 1) {
    out[0] = next_token(tokens, 1);
    return;
  }
  // One chunk: every weight tile is read once for all n tokens, which is
  // what makes checking n draft tokens cheaper than n decode steps.
  all_logits_ = vlogits_.data();
  forward_chunk(tokens, n, false);
  all_logits_ = nullptr;
  const int V = cfg_.vocab;
#pragma omp parallel for schedule(static)
  for (int t = 0; t < n; ++t) out[t] = argmax_row(vlogits_.data() + static_cast<size_t>(t) * V, V);
}

void Model::truncate(int pos) {
  if (pos < 0 || pos > pos_) throw std::out_of_range("truncate: pos must be in [0, pos()]");
  pos_ = pos;
}

void Model::forward_chunk(const int32_t* tokens, int T, bool want_logits) {
  const Config& c = cfg_;
  const int H = c.hidden, I = c.inter, hd = c.head_dim;
  const int qdim = c.n_heads * hd, kvdim = c.n_kv_heads * hd;
  const int qkvdim = qdim + 2 * kvdim;
  const int group = c.n_heads / c.n_kv_heads;
  const int half = hd / 2;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int pos0 = pos_;
  const size_t layer_kv = static_cast<size_t>(c.n_kv_heads) * max_ctx_ * hd;

  for (int t = 0; t < T; ++t) embed_row(tokens[t], x_ + static_cast<size_t>(t) * H);

  for (int l = 0; l < c.n_layers; ++l) {
    const Layer& L = layers_[l];
    float* kc = kcache_ + l * layer_kv;
    float* vc = vcache_ + l * layer_kv;

    // --- attention block: RMSNorm + QKV projection ---
    if (T == 1 && fuse_norm) {
      if (L.wqkv.q) rmsnorm_gemv_q8(x_, L.wqkv.q, L.wqkv.s, L.bqkv, qkv_, qkvdim, H, c.eps);
      else rmsnorm_gemv_f32(x_, L.wqkv.f, L.bqkv, qkv_, qkvdim, H, c.eps);
    } else if (fuse_norm) {
      // GEMM on the raw residual, then scale each token's row by its inv_rms.
      matmat(L.wqkv, x_, qkv_, T, nullptr);
      for (int t = 0; t < T; ++t) rinv_[t] = inv_rms(x_ + static_cast<size_t>(t) * H, H, c.eps);
#pragma omp parallel for schedule(static)
      for (int t = 0; t < T; ++t) {
        float* row = qkv_ + static_cast<size_t>(t) * qkvdim;
        for (int r = 0; r < qkvdim; ++r) row[r] = row[r] * rinv_[t] + L.bqkv[r];
      }
    } else {
      for (int t = 0; t < T; ++t)
        rmsnorm(x_ + static_cast<size_t>(t) * H, nullptr, xb_ + static_cast<size_t>(t) * H, H, c.eps);
      matmat(L.wqkv, xb_, qkv_, T, L.bqkv);
    }

    // --- RoPE, then write K/V into the cache ---
    for (int t = 0; t < T; ++t) {
      const int pos = pos0 + t;
      const float* cs = rope_cos_.data() + static_cast<size_t>(pos) * half;
      const float* sn = rope_sin_.data() + static_cast<size_t>(pos) * half;
      float* row = qkv_ + static_cast<size_t>(t) * qkvdim;
      for (int h = 0; h < c.n_heads; ++h) rope_inplace(row + h * hd, hd, cs, sn);
      for (int h = 0; h < c.n_kv_heads; ++h) {
        float* k = row + qdim + h * hd;
        rope_inplace(k, hd, cs, sn);
        const size_t off = (static_cast<size_t>(h) * max_ctx_ + pos) * hd;
        std::memcpy(kc + off, k, hd * sizeof(float));
        std::memcpy(vc + off, row + qdim + kvdim + h * hd, hd * sizeof(float));
      }
    }

    // --- causal attention, one task per (token, head) ---
#pragma omp parallel for collapse(2) schedule(static)
    for (int t = 0; t < T; ++t)
      for (int h = 0; h < c.n_heads; ++h) {
        const int kvh = h / group;
        const size_t off = static_cast<size_t>(kvh) * max_ctx_ * hd;
        attention_online(qkv_ + static_cast<size_t>(t) * qkvdim + h * hd,
                         kc + off, vc + off, pos0 + t + 1, hd, hd, scale,
                         att_ + static_cast<size_t>(t) * qdim + h * hd);
      }

    matmat(L.wo, att_, tmp_, T, nullptr);
    for (size_t i = 0; i < static_cast<size_t>(T) * H; ++i) x_[i] += tmp_[i];

    // --- MLP block: RMSNorm + SwiGLU, then down projection ---
    if (T == 1 && fuse_swiglu) {
      const float* in = x_;
      if (!fuse_norm) {
        // Separate RMSNorm pass first. The fused kernel then re-normalises a
        // vector whose RMS is already 1, which changes nothing beyond 1e-6.
        rmsnorm(x_, nullptr, xb_, H, c.eps);
        in = xb_;
      }
      if (L.wgu.q) rmsnorm_swiglu_q8(in, L.wgu.q, L.wgu.s, h_, I, H, c.eps);
      else rmsnorm_swiglu_f32(in, L.wgu.f, h_, I, H, c.eps);
    } else {
      const float* in = x_;
      if (!fuse_norm) {
        for (int t = 0; t < T; ++t)
          rmsnorm(x_ + static_cast<size_t>(t) * H, nullptr, xb_ + static_cast<size_t>(t) * H, H, c.eps);
        in = xb_;
      }
      matmat(L.wgu, in, gu_, T, nullptr);
      if (fuse_norm)
        for (int t = 0; t < T; ++t) rinv_[t] = inv_rms(x_ + static_cast<size_t>(t) * H, H, c.eps);
      if (T == 1) {
        // Unfused decode: a separate elementwise SwiGLU pass.
        const float s = fuse_norm ? rinv_[0] : 1.0f;
        for (int i = 0; i < I; ++i) {
          gu_[2 * i] *= s;
          gu_[2 * i + 1] *= s;
        }
        for (int i = 0; i < I; ++i) h_[i] = gu_[2 * i] / (1.0f + std::exp(-gu_[2 * i])) * gu_[2 * i + 1];
      } else {
#pragma omp parallel for schedule(static)
        for (int t = 0; t < T; ++t) {
          const float s = fuse_norm ? rinv_[t] : 1.0f;
          const float* gu = gu_ + static_cast<size_t>(t) * 2 * I;
          float* hh = h_ + static_cast<size_t>(t) * I;
          for (int i = 0; i < I; ++i) {
            const float g = gu[2 * i] * s, u = gu[2 * i + 1] * s;
            hh[i] = g / (1.0f + std::exp(-g)) * u;
          }
        }
      }
    }
    matmat(L.wd, h_, tmp_, T, nullptr);
    for (size_t i = 0; i < static_cast<size_t>(T) * H; ++i) x_[i] += tmp_[i];

    if (trace) {
      auto& tr = trace_[l];
      tr.insert(tr.end(), x_, x_ + static_cast<size_t>(T) * H);
    }
  }

  pos_ += T;
  if (all_logits_) {
    for (int t = 0; t < T; ++t)
      rmsnorm(x_ + static_cast<size_t>(t) * H, final_norm_, xb_ + static_cast<size_t>(t) * H, H, c.eps);
    matmat(embed_, xb_, all_logits_, T, nullptr);
  }
  if (want_logits) {
    rmsnorm(x_ + static_cast<size_t>(T - 1) * H, final_norm_, xb_, H, c.eps);
    matvec(embed_, xb_, logits_, nullptr);
  }
}

}  // namespace lle
