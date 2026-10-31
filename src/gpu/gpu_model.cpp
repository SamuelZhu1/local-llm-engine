#include "gpu_model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace lle {

namespace {

constexpr int kGroup = 64;

void check(cl_int err, const char* what) {
  if (err != CL_SUCCESS)
    throw std::runtime_error(std::string("OpenCL error ") + std::to_string(err) + " in " + what);
}

std::string read_file(const std::string& path, bool binary = false) {
  std::ifstream f(path, binary ? std::ios::binary : std::ios::in);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

std::string device_info(cl_device_id d, cl_device_info what) {
  size_t n = 0;
  clGetDeviceInfo(d, what, 0, nullptr, &n);
  std::string s(n, '\0');
  clGetDeviceInfo(d, what, n, s.data(), nullptr);
  while (!s.empty() && (s.back() == '\0' || s.back() == ' ')) s.pop_back();
  return s;
}

struct Header {
  char magic[4];
  uint32_t version, dtype, n_layers, hidden, inter, n_heads, n_kv_heads, head_dim, vocab;
  float eps, rope_theta;
};

// Walks the flat weights file with the same 64-byte alignment as the exporter.
class Reader {
 public:
  explicit Reader(const std::string& data) : d_(data) {}
  const uint8_t* take(size_t bytes) {
    off_ = (off_ + 63) & ~size_t(63);
    if (off_ + bytes > d_.size()) throw std::runtime_error("weights file is truncated");
    const uint8_t* p = reinterpret_cast<const uint8_t*>(d_.data()) + off_;
    off_ += bytes;
    return p;
  }
  void seek(size_t off) { off_ = off; }

 private:
  const std::string& d_;
  size_t off_ = 0;
};

}  // namespace

// Row-major INT8 matrix and its per-group scales -> the layout kgen chose.
// q8_tiled16 must match kgen/layout.py:to_tiled16.
void repack_q8(const int8_t* q, const float* s, int rows, int cols, const std::string& layout,
            std::vector<int8_t>& qo, std::vector<float>& so) {
  const int ng = cols / kGroup;
  qo.resize(static_cast<size_t>(rows) * cols);
  so.resize(static_cast<size_t>(rows) * ng);
  if (layout == "q8_rowmajor") {
    std::memcpy(qo.data(), q, qo.size());
    std::memcpy(so.data(), s, so.size() * sizeof(float));
    return;
  }
  if (layout != "q8_tiled16") throw std::runtime_error("unknown layout " + layout);
  if (rows % 16 || cols % 16) throw std::runtime_error("q8_tiled16 needs rows and cols divisible by 16");
  for (int r = 0; r < rows; ++r) {
    const size_t tile = static_cast<size_t>(r >> 4), rr = r & 15;
    for (int c = 0; c < cols; c += 16)
      std::memcpy(qo.data() + tile * 16 * cols + (static_cast<size_t>(c >> 4) << 8) + (rr << 4),
                  q + static_cast<size_t>(r) * cols + c, 16);
    for (int g = 0; g < ng; ++g)
      so[tile * 16 * ng + static_cast<size_t>(g) * 16 + rr] = s[static_cast<size_t>(r) * ng + g];
  }
}

GpuModel::GpuModel(const std::string& weights_path, const std::string& kernels_dir,
                   const GpuOptions& opt)
    : opt_(opt) {
  load_manifest(kernels_dir);
  pick_device(opt.device_index);
  cl_int err;
  ctx_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &err);
  check(err, "clCreateContext");
  queue_ = clCreateCommandQueue(ctx_, device_, CL_QUEUE_PROFILING_ENABLE, &err);
  check(err, "clCreateCommandQueue");
  profile_ = opt.profile;
  build_kernels(kernels_dir, opt.cache_dir.empty() ? kernels_dir + "/.cache" : opt.cache_dir);
  load_weights(weights_path);
  alloc_activations();
  decode_ = link(manifest_["programs"]["decode"]);
  prefill_ = link(manifest_["programs"]["prefill"]);
  launches_decode_ = static_cast<int>(decode_.launches.size());
  logits_.resize(vocab_);
}

GpuModel::~GpuModel() {
  if (queue_) clFinish(queue_);
  for (auto& [n, e] : events_) clReleaseEvent(e);
  for (auto& [n, m] : global_bufs_) clReleaseMemObject(m);
  for (auto& l : layer_bufs_)
    for (auto& [n, m] : l) clReleaseMemObject(m);
  for (auto& [n, k] : kernels_) clReleaseKernel(k.k);
  for (auto p : programs_) clReleaseProgram(p);
  if (queue_) clReleaseCommandQueue(queue_);
  if (ctx_) clReleaseContext(ctx_);
}

void GpuModel::load_manifest(const std::string& dir) {
  manifest_ = json::parse(read_file(dir + "/manifest.json"));
  if (manifest_["version"].as_int() != 1) throw std::runtime_error("unsupported manifest version");
  fused_ = manifest_["fused"].b;
}

void GpuModel::pick_device(int index) {
  cl_uint np = 0;
  clGetPlatformIDs(0, nullptr, &np);
  if (np == 0) throw std::runtime_error("no OpenCL platforms (is a GPU driver / ICD installed?)");
  std::vector<cl_platform_id> plats(np);
  clGetPlatformIDs(np, plats.data(), nullptr);
  std::vector<std::pair<cl_platform_id, cl_device_id>> all;
  for (auto p : plats) {
    cl_uint nd = 0;
    if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) != CL_SUCCESS) continue;
    std::vector<cl_device_id> ds(nd);
    clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, nd, ds.data(), nullptr);
    for (auto d : ds) all.emplace_back(p, d);
  }
  if (all.empty()) throw std::runtime_error("no OpenCL devices");
  size_t pick = 0;
  if (index >= 0) {
    if (static_cast<size_t>(index) >= all.size()) throw std::runtime_error("device index out of range");
    pick = static_cast<size_t>(index);
  } else {
    for (size_t i = 0; i < all.size(); ++i) {
      cl_device_type t;
      clGetDeviceInfo(all[i].second, CL_DEVICE_TYPE, sizeof(t), &t, nullptr);
      if (t & CL_DEVICE_TYPE_GPU) { pick = i; break; }
    }
  }
  platform_ = all[pick].first;
  device_ = all[pick].second;
  size_t n = 0;
  clGetPlatformInfo(platform_, CL_PLATFORM_NAME, 0, nullptr, &n);
  std::string pname(n, '\0');
  clGetPlatformInfo(platform_, CL_PLATFORM_NAME, n, pname.data(), nullptr);
  while (!pname.empty() && pname.back() == '\0') pname.pop_back();
  device_name_ = device_info(device_, CL_DEVICE_NAME) + " (" + pname + ")";
}

void GpuModel::build_kernels(const std::string& dir, const std::string& cache_dir) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::string salt = device_name_ + "|" + device_info(device_, CL_DRIVER_VERSION);
  const std::string options = "-cl-std=CL1.2";
  std::error_code ec;
  std::filesystem::create_directories(cache_dir, ec);  // no cache if this fails
  for (const auto& kv : manifest_["kernels"].arr) {
    Kernel K;
    K.name = kv["name"].str;
    const std::string src = read_file(dir + "/" + kv["file"].str);
    const std::string bin_path = cache_dir + "/" + K.name + "-" +
                                 std::to_string(fnv1a(src + salt + options)) + ".bin";
    cl_int err;
    cl_program prog = nullptr;
    // Program cache: reuse the driver's binary from an earlier run.
    std::ifstream bf(bin_path, std::ios::binary);
    if (bf) {
      const std::string bin = read_file(bin_path, true);
      const unsigned char* bp = reinterpret_cast<const unsigned char*>(bin.data());
      const size_t bl = bin.size();
      cl_int status;
      prog = clCreateProgramWithBinary(ctx_, 1, &device_, &bl, &bp, &status, &err);
      if (err == CL_SUCCESS && status == CL_SUCCESS &&
          clBuildProgram(prog, 1, &device_, options.c_str(), nullptr, nullptr) == CL_SUCCESS) {
        ++from_cache_;
      } else {
        if (prog) clReleaseProgram(prog);
        prog = nullptr;
      }
    }
    if (!prog) {
      const char* s = src.c_str();
      const size_t len = src.size();
      prog = clCreateProgramWithSource(ctx_, 1, &s, &len, &err);
      check(err, "clCreateProgramWithSource");
      if (clBuildProgram(prog, 1, &device_, options.c_str(), nullptr, nullptr) != CL_SUCCESS) {
        size_t n = 0;
        clGetProgramBuildInfo(prog, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        std::string log(n, '\0');
        clGetProgramBuildInfo(prog, device_, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
        throw std::runtime_error("building " + K.name + " failed:\n" + log);
      }
      size_t bin_size = 0;
      clGetProgramInfo(prog, CL_PROGRAM_BINARY_SIZES, sizeof(bin_size), &bin_size, nullptr);
      if (bin_size > 0) {
        std::string bin(bin_size, '\0');
        unsigned char* bp = reinterpret_cast<unsigned char*>(bin.data());
        clGetProgramInfo(prog, CL_PROGRAM_BINARIES, sizeof(bp), &bp, nullptr);
        std::ofstream out(bin_path, std::ios::binary);
        if (out) out.write(bin.data(), static_cast<std::streamsize>(bin.size()));
      }
    }
    programs_.push_back(prog);
    K.k = clCreateKernel(prog, K.name.c_str(), &err);
    check(err, ("clCreateKernel " + K.name).c_str());
    for (const auto& g : kv["global"].arr)
      K.glob.push_back({static_cast<int64_t>(g[0].num), static_cast<int64_t>(g[1].num),
                        static_cast<int64_t>(g[2].num), static_cast<int64_t>(g[3].num)});
    for (const auto& l : kv["local"].arr) K.local.push_back(static_cast<size_t>(l.num));
    kernels_[K.name] = K;
  }
  build_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

cl_mem GpuModel::upload(const void* data, size_t bytes) {
  cl_int err;
  cl_mem m = clCreateBuffer(ctx_, CL_MEM_READ_WRITE | (data ? CL_MEM_COPY_HOST_PTR : 0), bytes,
                            const_cast<void*>(data), &err);
  check(err, "clCreateBuffer");
  device_bytes_ += bytes;
  return m;
}

void GpuModel::load_weights(const std::string& path) {
  const std::string data = read_file(path, true);
  if (data.size() < 64) throw std::runtime_error("weights file too small");
  Header h;
  std::memcpy(&h, data.data(), sizeof(h));
  if (std::memcmp(h.magic, "LLME", 4) != 0 || h.version != 1)
    throw std::runtime_error("not an LLME v1 weights file");
  if (h.dtype != 1) throw std::runtime_error("the GPU backend needs an all-INT8 file (--dtype int8)");
  const auto& m = manifest_["model"];
  if (m["n_layers"].as_int() != static_cast<int>(h.n_layers) || m["hidden"].as_int() != static_cast<int>(h.hidden) ||
      m["inter"].as_int() != static_cast<int>(h.inter) || m["vocab"].as_int() != static_cast<int>(h.vocab) ||
      m["n_heads"].as_int() != static_cast<int>(h.n_heads) || m["head_dim"].as_int() != static_cast<int>(h.head_dim))
    throw std::runtime_error("kernels were compiled for a different model; rerun kgen build --model " + path);
  n_layers_ = static_cast<int>(h.n_layers);
  hidden_ = static_cast<int>(h.hidden);
  vocab_ = static_cast<int>(h.vocab);
  const int H = hidden_, I = static_cast<int>(h.inter), hd = static_cast<int>(h.head_dim);
  const int qdim = static_cast<int>(h.n_heads) * hd, kvdim = static_cast<int>(h.n_kv_heads) * hd;
  const auto& layouts = manifest_["layouts"];

  Reader rd(data);
  rd.seek(64);
  std::vector<int8_t> qo;
  std::vector<float> so;
  auto mat = [&](std::map<std::string, cl_mem>& dst, const std::string& name, int rows, int cols) {
    const auto* q = reinterpret_cast<const int8_t*>(rd.take(static_cast<size_t>(rows) * cols));
    const auto* s = reinterpret_cast<const float*>(rd.take(static_cast<size_t>(rows) * cols / kGroup * 4));
    repack_q8(q, s, rows, cols, layouts[name].str, qo, so);
    dst[name + ".q"] = upload(qo.data(), qo.size());
    dst[name + ".s"] = upload(so.data(), so.size() * sizeof(float));
    decode_weight_bytes_ += qo.size() + so.size() * sizeof(float);
  };
  layer_bufs_.resize(n_layers_);
  for (int l = 0; l < n_layers_; ++l) {
    auto& L = layer_bufs_[l];
    L["bqkv"] = upload(rd.take((qdim + 2 * kvdim) * 4), (qdim + 2 * kvdim) * 4);
    mat(L, "wqkv", qdim + 2 * kvdim, H);
    mat(L, "wo", H, qdim);
    mat(L, "wgu", 2 * I, H);
    mat(L, "wd", H, I);
  }
  global_bufs_["final_norm"] = upload(rd.take(H * 4), H * 4);
  mat(global_bufs_, "embed", vocab_, H);

  // RoPE tables, computed in double like the CPU engine.
  const int half = hd / 2;
  std::vector<float> cs(static_cast<size_t>(opt_.max_ctx) * half), sn(cs.size());
  for (int p = 0; p < opt_.max_ctx; ++p)
    for (int i = 0; i < half; ++i) {
      const double ang = p * std::pow(static_cast<double>(h.rope_theta), -2.0 * i / hd);
      cs[static_cast<size_t>(p) * half + i] = static_cast<float>(std::cos(ang));
      sn[static_cast<size_t>(p) * half + i] = static_cast<float>(std::sin(ang));
    }
  global_bufs_["rope_cos"] = upload(cs.data(), cs.size() * 4);
  global_bufs_["rope_sin"] = upload(sn.data(), sn.size() * 4);
  // KV cache, zero-filled
  const size_t kv = static_cast<size_t>(h.n_kv_heads) * opt_.max_ctx * hd * 4;
  std::vector<float> zeros(kv / 4, 0.0f);
  for (auto& L : layer_bufs_) {
    L["kcache"] = upload(zeros.data(), kv);
    L["vcache"] = upload(zeros.data(), kv);
  }
  scalars_[3] = opt_.max_ctx;
}

void GpuModel::alloc_activations() {
  const auto& m = manifest_["model"];
  const size_t T = opt_.max_chunk, H = hidden_, I = m["inter"].as_int();
  const size_t hd = m["head_dim"].as_int(), qdim = m["n_heads"].as_int() * hd,
               kvdim = m["n_kv_heads"].as_int() * hd;
  const std::pair<const char*, size_t> sizes[] = {
      {"tokens", T * 4}, {"x", T * H * 4}, {"xb", T * H * 4}, {"tmp", T * H * 4},
      {"qkv", T * (qdim + 2 * kvdim) * 4}, {"q", T * qdim * 4}, {"att", T * qdim * 4},
      {"gu", T * 2 * I * 4}, {"h", T * I * 4}, {"logits", static_cast<size_t>(vocab_) * 4}};
  for (const auto& [name, bytes] : sizes) global_bufs_[name] = upload(nullptr, bytes);
}

cl_mem GpuModel::buffer(const std::string& name, int layer) {
  if (name.rfind("L.", 0) == 0) {
    auto& L = layer_bufs_.at(layer);
    auto it = L.find(name.substr(2));
    if (it == L.end()) throw std::runtime_error("manifest binds unknown layer buffer " + name);
    return it->second;
  }
  auto it = global_bufs_.find(name);
  if (it == global_bufs_.end()) throw std::runtime_error("manifest binds unknown buffer " + name);
  return it->second;
}

GpuModel::Program GpuModel::link(const json::Value& prog) {
  static const std::map<std::string, int> scalar_ids = {
      {"T", 0}, {"pos0", 1}, {"Tm1", 2}, {"max_ctx", 3}, {"zero", 4}};
  Program out;
  auto add = [&](const json::Value& launch, int layer) {
    Launch L;
    L.kernel = &kernels_.at(launch["kernel"].str);
    const json::Value* spec = nullptr;
    for (const auto& kv : manifest_["kernels"].arr)
      if (kv["name"].str == L.kernel->name) spec = &kv;
    for (const auto& a : (*spec)["args"].arr) {
      const std::string& bind = launch["bind"][a[0].str].str;
      Arg arg;
      if (a[1].str == "int") {
        arg.scalar = true;
        arg.scalar_id = scalar_ids.at(bind);
      } else {
        arg.mem = buffer(bind, layer);
      }
      L.args.push_back(arg);
    }
    out.launches.push_back(std::move(L));
  };
  for (const auto& l : prog["pre"].arr) add(l, 0);
  for (int layer = 0; layer < n_layers_; ++layer)
    for (const auto& l : prog["layer"].arr) add(l, layer);
  for (const auto& l : prog["post"].arr) add(l, 0);
  return out;
}

void GpuModel::run(Program& p, int T) {
  scalars_[0] = T;
  scalars_[1] = pos_;
  scalars_[2] = T - 1;
  for (auto& L : p.launches) {
    Kernel& K = *L.kernel;
    for (size_t i = 0; i < L.args.size(); ++i) {
      cl_int err;
      if (L.args[i].scalar) {
        const cl_int v = static_cast<cl_int>(scalars_[L.args[i].scalar_id]);
        err = clSetKernelArg(K.k, static_cast<cl_uint>(i), sizeof(v), &v);
      } else {
        err = clSetKernelArg(K.k, static_cast<cl_uint>(i), sizeof(cl_mem), &L.args[i].mem);
      }
      check(err, "clSetKernelArg");
    }
    size_t gsz[3], lsz[3];
    for (size_t d = 0; d < K.glob.size(); ++d) {
      const auto& g = K.glob[d];
      const int64_t n = g[0] * T + g[1];
      gsz[d] = static_cast<size_t>((n + g[2] - 1) / g[2] * g[3]);
      lsz[d] = K.local[d];
    }
    cl_event ev = nullptr;
    check(clEnqueueNDRangeKernel(queue_, K.k, static_cast<cl_uint>(K.glob.size()), nullptr, gsz, lsz,
                                 0, nullptr, profile_ ? &ev : nullptr),
          K.name.c_str());
    if (profile_) events_.emplace_back(K.name, ev);
  }
}

const float* GpuModel::prefill(const int32_t* tokens, int n) {
  if (pos_ + n > opt_.max_ctx) throw std::runtime_error("context is full");
  cl_mem tok = global_bufs_["tokens"];
  for (int i = 0; i < n; i += opt_.max_chunk) {
    const int T = std::min(opt_.max_chunk, n - i);
    check(clEnqueueWriteBuffer(queue_, tok, CL_FALSE, 0, T * sizeof(int32_t), tokens + i, 0, nullptr, nullptr),
          "write tokens");
    run(T == 1 ? decode_ : prefill_, T);
    pos_ += T;
  }
  check(clEnqueueReadBuffer(queue_, global_bufs_["logits"], CL_TRUE, 0, logits_.size() * 4, logits_.data(), 0,
                            nullptr, nullptr),
        "read logits");
  collect_times();
  return logits_.data();
}

std::vector<float> GpuModel::prefill_all(const int32_t* tokens, int n) {
  if (pos_ + n > opt_.max_ctx) throw std::runtime_error("context is full");
  if (!have_all_) {
    global_bufs_["all_logits"] = upload(nullptr, static_cast<size_t>(opt_.max_chunk) * vocab_ * 4);
    prefill_all_ = link(manifest_["programs"]["prefill_all"]);
    have_all_ = true;
  }
  std::vector<float> out(static_cast<size_t>(n) * vocab_);
  cl_mem tok = global_bufs_["tokens"];
  for (int i = 0; i < n; i += opt_.max_chunk) {
    const int T = std::min(opt_.max_chunk, n - i);
    check(clEnqueueWriteBuffer(queue_, tok, CL_FALSE, 0, T * sizeof(int32_t), tokens + i, 0, nullptr, nullptr),
          "write tokens");
    run(prefill_all_, T);
    pos_ += T;
    check(clEnqueueReadBuffer(queue_, global_bufs_["all_logits"], CL_TRUE, 0, static_cast<size_t>(T) * vocab_ * 4,
                              out.data() + static_cast<size_t>(i) * vocab_, 0, nullptr, nullptr),
          "read all_logits");
  }
  collect_times();
  return out;
}

void GpuModel::collect_times() {
  if (profile_) {
    for (auto& [name, ev] : events_) {
      cl_ulong a = 0, b = 0;
      clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(a), &a, nullptr);
      clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(b), &b, nullptr);
      auto& t = times_[name];
      t.total_us += (b - a) / 1e3;
      t.calls += 1;
      clReleaseEvent(ev);
    }
    events_.clear();
  }
}

const float* GpuModel::decode(int32_t token) { return prefill(&token, 1); }

void GpuModel::set_profile(bool on) {
  clFinish(queue_);
  profile_ = on;
}

double GpuModel::copy_bandwidth_gbs(size_t bytes, int runs) {
  cl_int err;
  cl_mem a = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, bytes, nullptr, &err);
  check(err, "probe buffer");
  cl_mem b = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, bytes, nullptr, &err);
  check(err, "probe buffer");
  const cl_uint pattern = 0x3f800000u;
  check(clEnqueueFillBuffer(queue_, a, &pattern, sizeof(pattern), 0, bytes, 0, nullptr, nullptr), "fill");
  std::vector<double> t;
  for (int i = 0; i < runs + 2; ++i) {
    cl_event ev;
    check(clEnqueueCopyBuffer(queue_, a, b, 0, 0, bytes, 0, nullptr, &ev), "copy");
    clWaitForEvents(1, &ev);
    cl_ulong s = 0, e = 0;
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(s), &s, nullptr);
    clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(e), &e, nullptr);
    clReleaseEvent(ev);
    if (i >= 2) t.push_back((e - s) / 1e9);
  }
  clReleaseMemObject(a);
  clReleaseMemObject(b);
  std::sort(t.begin(), t.end());
  return 2.0 * bytes / t[t.size() / 2] / 1e9;  // read + write
}

}  // namespace lle
