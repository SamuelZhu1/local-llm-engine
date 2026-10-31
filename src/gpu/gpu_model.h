// OpenCL backend: runs the kernels and launch program that kgen generated
// (manifest.json + kernels/*.cl) on a GPU, with the weights and the KV cache
// kept in device buffers.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include "json.h"

namespace lle {

struct GpuOptions {
  int device_index = -1;      // -1: first GPU, else index in the platform/device list
  int max_ctx = 2048;
  int max_chunk = 256;        // prefill chunk length (tokens per GEMM launch)
  bool profile = false;       // per-kernel timing with profiling events
  std::string cache_dir;      // compiled program binaries ("" = <kernels_dir>/.cache)
};

// Repacks a row-major INT8 matrix + scales into `layout` ("q8_rowmajor" or
// "q8_tiled16"), exactly as kgen/layout.py does.
void repack_q8(const int8_t* q, const float* s, int rows, int cols, const std::string& layout,
               std::vector<int8_t>& qo, std::vector<float>& so);

struct KernelTime {
  double total_us = 0;
  int calls = 0;
};

class GpuModel {
 public:
  GpuModel(const std::string& weights_path, const std::string& kernels_dir,
           const GpuOptions& opt = {});
  ~GpuModel();
  GpuModel(const GpuModel&) = delete;
  GpuModel& operator=(const GpuModel&) = delete;

  // Same contract as the CPU Model: run tokens at the current position and
  // return the logits of the last one (host copy, valid until the next call).
  const float* prefill(const int32_t* tokens, int n);
  const float* decode(int32_t token);
  // Logits for every prompt position ([n x vocab]), for perplexity. Uses the
  // manifest's prefill_all program (lm_head as a GEMM over all rows).
  std::vector<float> prefill_all(const int32_t* tokens, int n);
  void reset() { pos_ = 0; }
  int pos() const { return pos_; }
  int vocab() const { return vocab_; }

  std::string device_name() const { return device_name_; }
  bool fused() const { return fused_; }
  int launches_per_token() const { return launches_decode_; }
  double build_seconds() const { return build_seconds_; }
  int programs_from_cache() const { return from_cache_; }
  // Bytes of INT8 weights + scales one decode step reads (all layers + lm_head).
  size_t decode_weight_bytes() const { return decode_weight_bytes_; }
  size_t device_bytes() const { return device_bytes_; }

  // Per-kernel device time collected while profile is on.
  std::map<std::string, KernelTime> kernel_times() const { return times_; }
  void clear_times() { times_.clear(); }
  void set_profile(bool on);

  // Achievable device memory bandwidth (GB/s), measured by timing a large
  // clEnqueueCopyBuffer (bytes read + bytes written).
  double copy_bandwidth_gbs(size_t bytes = size_t(256) << 20, int runs = 10);

 private:
  struct Arg {
    bool scalar = false;
    int scalar_id = 0;        // index into scalars_
    cl_mem mem = nullptr;
  };
  struct Kernel {
    std::string name;
    cl_kernel k = nullptr;
    std::vector<std::array<int64_t, 4>> glob;
    std::vector<size_t> local;
  };
  struct Launch {
    Kernel* kernel;
    std::vector<Arg> args;
  };
  struct Program {
    std::vector<Launch> launches;  // pre, every layer, post, flattened
  };

  void load_manifest(const std::string& dir);
  void pick_device(int index);
  void build_kernels(const std::string& dir, const std::string& cache_dir);
  void load_weights(const std::string& path);
  void alloc_activations();
  Program link(const json::Value& prog);
  cl_mem buffer(const std::string& name, int layer);
  cl_mem upload(const void* data, size_t bytes);
  void run(Program& p, int T);
  void collect_times();

  json::Value manifest_;
  std::string device_name_;
  bool fused_ = false;
  int launches_decode_ = 0;
  cl_platform_id platform_ = nullptr;
  cl_device_id device_ = nullptr;
  cl_context ctx_ = nullptr;
  cl_command_queue queue_ = nullptr;
  bool profile_ = false;

  GpuOptions opt_;
  int n_layers_ = 0, hidden_ = 0, vocab_ = 0;
  int pos_ = 0;
  std::map<std::string, Kernel> kernels_;
  std::vector<cl_program> programs_;
  std::map<std::string, cl_mem> global_bufs_;
  std::vector<std::map<std::string, cl_mem>> layer_bufs_;
  Program decode_, prefill_, prefill_all_;
  bool have_all_ = false;
  int64_t scalars_[5] = {0, 0, 0, 0, 0};  // T, pos0, Tm1, max_ctx, zero
  std::vector<float> logits_;
  std::map<std::string, KernelTime> times_;
  std::vector<std::pair<std::string, cl_event>> events_;
  double build_seconds_ = 0;
  int from_cache_ = 0;
  size_t decode_weight_bytes_ = 0;
  size_t device_bytes_ = 0;
};

}  // namespace lle
