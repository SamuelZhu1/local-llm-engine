// Benchmarks the OpenCL backend on a real model, without Python:
//   bench_gpu --weights qwen_int8.bin --kernels gpu_build/fused --kernels gpu_build/unfused [--cpu]
// For each kernel directory: decode tok/s (128 tokens after a 32-token
// prompt) and prefill tok/s (512-token prompt), median of --runs runs, then
// one profiled decode for the per-kernel time breakdown and the weight-read
// bandwidth. --cpu also times the CPU engine on the same machine.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "gpu/gpu_model.h"
#ifdef LLE_WITH_CPU
#include "model.h"
#endif

namespace {

using clk = std::chrono::steady_clock;

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

std::vector<int32_t> prompt_tokens(int n, int vocab) {
  // Deterministic, spread over the vocabulary (no tokenizer needed here).
  std::vector<int32_t> t(n);
  uint32_t x = 12345;
  for (auto& v : t) {
    x = x * 1664525u + 1013904223u;
    v = static_cast<int32_t>((x >> 8) % std::min(vocab, 100000));
  }
  return t;
}

int argmax(const float* p, int n) { return static_cast<int>(std::max_element(p, p + n) - p); }

template <typename M>
std::pair<double, double> time_model(M& m, int vocab, int prompt, int gen, int prefill_len, int runs) {
  std::vector<double> dec, pre;
  const auto ptoks = prompt_tokens(prompt, vocab);
  const auto ltoks = prompt_tokens(prefill_len, vocab);
  for (int r = 0; r < runs + 1; ++r) {  // first run is a warm-up
    m.reset();
    int t = argmax(m.prefill(ptoks.data(), prompt), vocab);
    auto t0 = clk::now();
    for (int i = 0; i < gen; ++i) t = argmax(m.decode(t), vocab);
    const double d = std::chrono::duration<double>(clk::now() - t0).count();
    m.reset();
    t0 = clk::now();
    m.prefill(ltoks.data(), prefill_len);
    const double p = std::chrono::duration<double>(clk::now() - t0).count();
    if (r > 0) {
      dec.push_back(gen / d);
      pre.push_back(prefill_len / p);
    }
  }
  return {median(dec), median(pre)};
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights, json_out;
  std::vector<std::string> dirs;
  int device = -1, runs = 5, prompt = 32, gen = 128, prefill_len = 512, threads = 0;
  bool cpu = false;
  double peak_gbs = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--weights") weights = next();
    else if (a == "--kernels") dirs.push_back(next());
    else if (a == "--device") device = std::stoi(next());
    else if (a == "--runs") runs = std::stoi(next());
    else if (a == "--gen") gen = std::stoi(next());
    else if (a == "--prefill") prefill_len = std::stoi(next());
    else if (a == "--cpu") cpu = true;
    else if (a == "--threads") threads = std::stoi(next());
    else if (a == "--peak-gbs") peak_gbs = std::stod(next());
    else if (a == "--json") json_out = next();
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  if (weights.empty() || (dirs.empty() && !cpu)) {
    std::fprintf(stderr, "usage: bench_gpu --weights int8.bin --kernels DIR [--kernels DIR2] [--cpu] "
                         "[--runs 5] [--gen 128] [--prefill 512] [--device N] [--json out.json]\n");
    return 2;
  }
  std::string js = "{\n  \"runs\": " + std::to_string(runs) + ", \"prompt\": " + std::to_string(prompt) +
                   ", \"gen\": " + std::to_string(gen) + ", \"prefill\": " + std::to_string(prefill_len) +
                   ",\n  \"results\": [\n";
  bool first = true;
  for (const auto& dir : dirs) {
    lle::GpuOptions o;
    o.device_index = device;
    o.max_ctx = std::max(2048, prefill_len + 8);
    auto m = std::make_unique<lle::GpuModel>(weights, dir, o);
    std::printf("== %s on %s (%s, %d launches per token, kernels built in %.1f s, %d from cache)\n",
                dir.c_str(), m->device_name().c_str(), m->fused() ? "fused" : "unfused",
                m->launches_per_token(), m->build_seconds(), m->programs_from_cache());
    auto [dec, pre] = time_model(*m, m->vocab(), prompt, gen, prefill_len, runs);
    // One profiled decode run for the per-kernel breakdown.
    m->set_profile(true);
    m->reset();
    const auto ptoks = prompt_tokens(prompt, m->vocab());
    int t = argmax(m->prefill(ptoks.data(), prompt), m->vocab());
    m->clear_times();
    for (int i = 0; i < gen; ++i) t = argmax(m->decode(t), m->vocab());
    auto times = m->kernel_times();
    m->set_profile(false);
    double total = 0, mv_us = 0;
    for (auto& [n, kt] : times) {
      total += kt.total_us;
      if (n.rfind("mv_", 0) == 0) mv_us += kt.total_us;
    }
    const double copy_gbs = m->copy_bandwidth_gbs();
    const double wbytes = static_cast<double>(m->decode_weight_bytes());
    const double decode_gbs = wbytes * dec / 1e9;               // whole decode step
    const double matvec_gbs = wbytes * gen / (mv_us / 1e6) / 1e9;  // matvec kernels only
    std::printf("decode  %.1f tok/s   prefill(%d) %.1f tok/s\n", dec, prefill_len, pre);
    std::printf("weights %.0f MB per token; decode reads them at %.1f GB/s, matvec kernels at %.1f GB/s; "
                "copy probe %.1f GB/s%s\n",
                wbytes / 1e6, decode_gbs, matvec_gbs, copy_gbs,
                peak_gbs > 0 ? (", spec " + std::to_string(peak_gbs) + " GB/s").c_str() : "");
    std::vector<std::pair<std::string, lle::KernelTime>> sorted(times.begin(), times.end());
    std::sort(sorted.begin(), sorted.end(),
              [](auto& a, auto& b) { return a.second.total_us > b.second.total_us; });
    std::printf("per decoded token (profiled run, device time %.0f us/token):\n", total / gen);
    for (auto& [n, kt] : sorted)
      std::printf("  %-28s %8.1f us  %5.1f%%  (%d launches)\n", n.c_str(), kt.total_us / gen,
                  100 * kt.total_us / total, kt.calls / gen);
    js += std::string(first ? "" : ",\n") + "   {\"kernels\": \"" + dir + "\", \"device\": \"" + m->device_name() +
          "\", \"fused\": " + (m->fused() ? "true" : "false") +
          ", \"launches_per_token\": " + std::to_string(m->launches_per_token()) +
          ", \"decode_tok_s\": " + std::to_string(dec) + ", \"prefill_tok_s\": " + std::to_string(pre) +
          ", \"weight_bytes_per_token\": " + std::to_string(static_cast<long long>(wbytes)) +
          ", \"decode_weight_gbs\": " + std::to_string(decode_gbs) +
          ", \"matvec_weight_gbs\": " + std::to_string(matvec_gbs) +
          ", \"copy_probe_gbs\": " + std::to_string(copy_gbs) + ", \"per_kernel_us_per_token\": {";
    bool f2 = true;
    for (auto& [n, kt] : sorted) {
      js += std::string(f2 ? "" : ", ") + "\"" + n + "\": " + std::to_string(kt.total_us / gen);
      f2 = false;
    }
    js += "}}";
    first = false;
  }
#ifdef LLE_WITH_CPU
  if (cpu) {
    lle::Model m(weights, threads, 2048);
    auto [dec, pre] = time_model(m, m.config().vocab, prompt, gen, prefill_len, runs);
    std::printf("== CPU engine (%d threads): decode %.1f tok/s   prefill(%d) %.1f tok/s\n", threads, dec,
                prefill_len, pre);
    js += std::string(first ? "" : ",\n") + "   {\"kernels\": \"cpu\", \"decode_tok_s\": " + std::to_string(dec) +
          ", \"prefill_tok_s\": " + std::to_string(pre) + "}";
  }
#else
  if (cpu) std::printf("(built without the CPU engine; --cpu ignored)\n");
#endif
  js += "\n  ]\n}\n";
  if (!json_out.empty()) {
    std::ofstream(json_out) << js;
    std::printf("wrote %s\n", json_out.c_str());
  }
  return 0;
}
