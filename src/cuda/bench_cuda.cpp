// Standalone CUDA benchmark for Nsight Systems / Nsight Compute.
//
//   bench_cuda weights_int8.bin [--prompt 512] [--gen 128] [--runs 10]
//              [--decode fused|unfused] [--no-graph] [--prefill cublas|custom]
//              [--layout warp|thread|tiled] [--max-ctx 4096]
//
// Prints the median and IQR of prefill time and decode time per token.
// The timed region is wrapped in cudaProfilerStart/Stop and NVTX ranges, so
//   nsys profile --capture-range=cudaProfilerApi bench_cuda ...
//   ncu --profile-from-start off --set full bench_cuda ... --runs 1 --gen 4
// only record the measured work.
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "cuda/cuda_model.h"

namespace {

struct Stats {
  double median, q1, q3;
};
Stats stats(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  auto at = [&](double f) { return double(v[static_cast<size_t>(f * (v.size() - 1) + 0.5)]); };
  return {at(0.5), at(0.25), at(0.75)};
}

[[noreturn]] void usage() {
  std::fprintf(stderr,
               "usage: bench_cuda weights_int8.bin [--prompt N] [--gen N] [--runs N]\n"
               "       [--decode fused|unfused] [--no-graph] [--prefill cublas|custom]\n"
               "       [--layout warp|thread|tiled] [--max-ctx N]\n");
  std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) usage();
  const std::string path = argv[1];
  int prompt = 512, gen = 128, runs = 10;
  lle::CudaOptions o;
  o.max_ctx = 4096;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (a == "--prompt") prompt = std::atoi(next().c_str());
    else if (a == "--gen") gen = std::atoi(next().c_str());
    else if (a == "--runs") runs = std::atoi(next().c_str());
    else if (a == "--max-ctx") o.max_ctx = std::atoi(next().c_str());
    else if (a == "--no-graph") o.graph = false;
    else if (a == "--decode") {
      const std::string v = next();
      if (v == "fused") o.fused = true;
      else if (v == "unfused") { o.fused = false; }
      else usage();
    } else if (a == "--prefill") {
      const std::string v = next();
      if (v == "cublas") o.prefill_cublas = true;
      else if (v == "custom") o.prefill_cublas = false;
      else usage();
    } else if (a == "--layout") {
      const std::string v = next();
      if (v == "warp") o.layout = lle::MatvecLayout::kWarpRow;
      else if (v == "thread") o.layout = lle::MatvecLayout::kThreadRow;
      else if (v == "tiled") o.layout = lle::MatvecLayout::kThreadTiled;
      else usage();
    } else usage();
  }
  if (prompt + gen > o.max_ctx) {
    std::fprintf(stderr, "prompt + gen (%d) is over --max-ctx (%d)\n", prompt + gen, o.max_ctx);
    return 2;
  }

  try {
    lle::CudaModel m(path, o);
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> pick(0, m.vocab() - 1);
    std::vector<int32_t> ids(prompt);
    for (auto& t : ids) t = pick(rng);

    std::printf("device      %s\n", m.device_name().c_str());
    std::printf("decode      %s, %s, %d launches per token\n", o.fused ? "fused" : "unfused",
                o.graph ? "CUDA Graph" : "stream launches", m.launches_per_token());
    std::printf("prefill     %s\n", o.prefill_cublas ? "cuBLAS FP16 tensor cores" : "custom INT8 GEMM");

    cudaProfilerStart();
    nvtxRangePushA("prefill");
    const auto tp = m.time_prefill(ids.data(), prompt, runs);
    nvtxRangePop();
    m.prefill(ids.data(), prompt);  // fill the cache for decode
    nvtxRangePushA("decode");
    const auto td = m.time_decode(ids.back(), gen, runs);
    nvtxRangePop();
    cudaProfilerStop();

    const Stats p = stats(tp.ms), d = stats(td.ms);
    std::printf("prefill %4d tokens   median %8.2f ms  IQR %.2f-%.2f  (%.0f tokens/s)\n", prompt,
                p.median, p.q1, p.q3, prompt / (p.median * 1e-3));
    std::printf("decode  %4d tokens   median %8.3f ms/token  IQR %.3f-%.3f  (%.1f tokens/s)\n", gen,
                d.median / gen, d.q1 / gen, d.q3 / gen, gen / (d.median * 1e-3));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
