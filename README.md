# local-llm-engine

A C++ inference engine that runs **Qwen2.5-0.5B-Instruct** on a laptop-class CPU,
with hand-written AVX2 + OpenMP kernels, INT8 weight quantization and fused
RMSNorm / SwiGLU kernels, behind a small pybind11 Python API.

I built it for my co-op application tracker, which used to send every recruiting
email to a hosted LLM API to read the company, role and status. A 0.5B model is
enough for that job, so the goal was to run it locally, and to learn what makes
LLM inference fast by writing the kernels instead of calling a library.

## Results

Measured on a 4-core Intel Xeon (2.1 GHz, AVX2/FMA) with 4 threads, against
Hugging Face Transformers + PyTorch FP32 on the same machine and thread count.
Decode is 128 greedy tokens after a 32-token prompt; prefill is a 512-token
prompt; each number is the median of 5 runs. Accuracy uses the first 16,384
tokens of the WikiText-2 test split in 512-token windows.

| | PyTorch FP32 | Engine FP32 | Engine INT8 |
|---|---|---|---|
| Weight memory | 1.98 GB | 1.98 GB | **0.52 GB** |
| Decode | 14.1 tok/s | 15.4 tok/s | **32.8 tok/s (2.3x)** |
| Prefill (512 tokens) | 292.8 tok/s | 128.3 tok/s | 133.2 tok/s |
| WikiText-2 perplexity | 17.432 | 17.432 | 17.436 (+0.03%) |
| Logit PCC vs PyTorch (mean) | - | 0.9999999999 | 0.9995 |
| Same top-1 token as PyTorch | - | 100% | 97.3% |

Raw numbers: [`results/`](results/). The decode speed-up held at 2.3x across two
separate benchmark runs (absolute tok/s moved about 10% between runs on this
shared VM).

What the numbers say:

- **Decode is memory-bound, so INT8 pays off almost in proportion to bytes.**
  Every generated token reads all ~494M weights. INT8 with one FP32 scale per
  64 weights is 1.06 bytes per weight instead of 4, and decode runs 2.1x faster
  than the engine's own FP32 path.
- **Group-wise INT8 is close to lossless on this model.** Perplexity moves by
  0.03%. Keeping the tied embedding / lm_head in FP32 (`--fp32-embed`) costs
  another 0.4 GB and changes perplexity by less than 0.1%, so it is not worth it.
- **Fusion barely matters on a CPU.** Fusing RMSNorm into the following matmul
  and computing gate, up and SiLU*mul in one pass measured +3 to +4% (median of
  6 interleaved rounds), inside the ±7% run-to-run noise. The normalised vector
  is 3.5 KB and already sits in L1 cache, while each layer streams ~20 MB of
  weights from DRAM. On an accelerator where the intermediate would otherwise
  take a round trip through DRAM, the same fusion matters much more.
- **Prefill is the weak spot.** PyTorch uses MKL/oneDNN SGEMM, and my tiled GEMM
  (32-row tiles, 256-wide reduction chunks, each INT8 tile dequantized once per
  prompt chunk) is 2.2x slower. The next step is a register-blocked micro-kernel
  that reuses each loaded weight vector across several tokens.
- **perf** puts 81% of decode samples in the engine's kernels and 15% in libgomp
  (threads waiting at OpenMP barriers, including while the main thread runs
  serial work such as RoPE and sampling).

## How it works

```
tracker (Python) -> HF tokenizer -> llmengine.Model.prefill/decode (pybind11)
                                        |
                       mmap weights.bin, one preallocated arena
                                        |
     per layer: [RMSNorm+QKV matmul] -> RoPE -> KV cache -> online-softmax attention
                -> o_proj -> [RMSNorm+gate/up+SwiGLU] -> down_proj
                                        |
                        final RMSNorm -> lm_head (tied embedding)
```

- **Weights** (`scripts/export_weights.py`): converts the Hugging Face checkpoint
  to one flat file. The RMSNorm gammas are folded into the QKV and gate/up
  matrices so the norm becomes a single scalar per token applied after the
  matmul. Gate and up rows are interleaved so one kernel reads both.
- **INT8** (`src/kernels.cpp`): symmetric per-group (64) quantization. The
  matvec kernel loads 16 int8 weights, widens them to float in registers, FMAs
  with the activations, and scales each group's partial sum once. FP32 weights
  never exist in memory.
- **Attention**: single pass with online softmax (running max and sum, rescaling
  the accumulator when the max changes), grouped-query attention with 7 query
  heads per KV head, rotate-half RoPE from precomputed tables.
- **Memory**: activations and the KV cache live in one arena sized at load, so
  decoding allocates nothing: `tools/count_allocs.cpp` counts 0 `malloc` and
  0 `operator new` calls over 200 decoded tokens. With the default 2,048-token
  context the arena is 71 MB.

## GPU backend: kgen, a small OpenCL kernel compiler

Hand-writing every fused kernel for a CPU was slow, and my laptop's GPU sat
idle, so the GPU backend's kernels are not written by hand. `kgen/` is a small
compiler (Python) that takes the model's op graph, fuses ops, picks a
schedule for each kernel, and generates OpenCL C. A C++ host backend
(`src/gpu/`) loads what it generates and runs the model on the GPU.

```
model config (weights header or JSON)
  -> graph IR: embed, rmsnorm, matmul, add_bias, rope_kv, attention, residual_add, swiglu, ...
  -> fusion pass      rmsnorm -> per-token scale of the next matmul (gammas are folded at export)
                      bias / residual add -> matmul epilogue
                      RoPE + KV-cache write, SwiGLU -> pair epilogues (matrix-vector kernels only)
  -> schedule         default, or the autotuner's best for this device (tune_cache.json)
  -> layout pass      weights stay row-major, or q8_tiled16 if the chosen kernel owns a row per work-item
  -> OpenCL C codegen sizes, tiles, vector widths and unrolling baked in as constants
  -> manifest.json    kernels, argument bindings, launch grids, decode / prefill programs
C++ host (OpenCL 1.2): builds each kernel once and caches the binary, keeps INT8 weights and the
KV cache in device buffers, binds buffers by name and replays the decode or prefill program.
```

- **Fusion.** A decoded token is 291 kernel launches unfused (12 per layer) and
  123 fused (5 per layer: QKV+norm+bias+RoPE+KV write, attention, o_proj+residual,
  gate/up+norm+SwiGLU, down+residual). The pass logs why it fuses or refuses each
  op (`python -m kgen build ... --explain`). RoPE and SwiGLU read two output rows
  at once, so they only fuse into the matrix-vector kernel, where one work-item
  owns both rows; in the prefill GEMM tile those rows land on different
  work-items, and attention reduces over the whole KV cache, so neither fuses there.
- **Schedules.** Decode matrix-vector kernels: a cooperative variant (several
  work-items split a row's columns, then reduce in local memory) and a
  row-per-work-item variant on the `q8_tiled16` layout (16 rows' 16-byte chunks
  stored together so neighbouring work-items read neighbouring bytes). Knobs:
  work-group size, rows per work-group, vector width (4/8/16), unroll factor
  (separate accumulators per step), staging the input vector in local memory.
  Prefill GEMM: row and token tile sizes, register micro-tile, K tile, and an
  FP16 variant (`cl_khr_fp16`) that keeps tiles and products in half precision
  and accumulates each K tile into FP32.
- **Autotuner** (`python -m kgen tune`). Compiles every candidate on the device,
  reads `CL_KERNEL_PRIVATE_MEM_SIZE` (non-zero means register spills) and
  `CL_KERNEL_WORK_GROUP_SIZE` (smaller than the schedule's work-group means the
  registers per work-item no longer fit a whole work-group, so it is rejected),
  checks the output against numpy, then times it with profiling events.
- **Correctness.** Every schedule in the search space (1,568 across the
  nine matmul kernels) is checked against numpy on PoCL, the portable OpenCL
  runtime for CPUs, with `KGEN_FULL_SPACE=1`; CI checks a fixed sample of 30 per
  kernel. The full model on the GPU backend is compared with the CPU engine
  (`tests/test_gpu_model.py`, `scripts/accuracy_gpu.py`).

GPU timings: not measured yet. The kernels and the backend pass their correctness tests on PoCL in CI.

Run it on a GPU (Windows or Linux, any OpenCL 1.2 GPU driver):

```bash
pip install numpy pyopencl                       # kgen needs only these
python -m kgen devices
python -m kgen tune  --model qwen_int8.bin --budget 60            # writes tune_cache.json
python -m kgen build --model qwen_int8.bin --out gpu_build/fused  # uses tune_cache.json if present
cmake -S . -B build && cmake --build build --config Release       # builds bench_gpu
build/bench_gpu --weights qwen_int8.bin --kernels gpu_build/fused --cpu
# or every measurement at once:
python scripts/run_gpu_measurements.py --model-dir Qwen2.5-0.5B-Instruct --weights qwen_int8.bin \
    --wikitext test-00000-of-00001.parquet --bench build/bench_gpu
```

On Windows, CMake downloads the Khronos OpenCL headers and ICD loader if no
OpenCL SDK is installed; the GPU driver provides the OpenCL runtime.

## CUDA backend

kgen's OpenCL kernels run on any GPU, but on an NVIDIA card the questions I
wanted to answer need CUDA's own tools: where does decode time go between
kernel launches (Nsight Systems), how close does a kernel get to the memory
bandwidth (Nsight Compute), and how far is my GEMM from cuBLAS on tensor
cores. `src/cuda/` is a hand-written CUDA backend for the same weights file.

```
decode (one token, memory bound: every step reads all INT8 weights once)
  fused:   [norm+QKV+bias+RoPE+KV write] [attention] [o_proj+residual]
           [norm+gate/up+SwiGLU] [down+residual]          5 launches per layer
  unfused: one kernel per op                              12 launches per layer
  + embed, final norm, lm_head, argmax on the GPU         -> 124 vs 292 per token (24 layers)
  CUDA Graph: token and position live in device memory and argmax writes the
  next token, so the whole fused step is captured once and replayed with no
  host work between tokens
prefill (many tokens, compute bound)
  custom:  INT8 tiled GEMM, 64x64 output tile, each INT8 tile dequantized once
           into shared memory and reused by 64 tokens
  cuBLAS:  weights converted to FP16 once at load, cublasGemmEx on tensor cores
           with FP32 accumulation
```

- **Matvec layouts.** The decode matrix-vector kernel comes in three data
  layouts so their bandwidth can be compared: a warp per row (32 threads
  split a row, reads are coalesced), a thread per row on row-major weights
  (each thread walks its own row, so a warp's loads hit 32 rows), and a
  thread per row on 16-row tiles (the same 16-byte chunk of 16 rows stored
  together, so the loads are coalesced again).
- **Correctness.** `tests/test_cuda_model.py` checks every decode variant,
  both prefill paths, chunked prefill, on-device greedy generation and each
  matvec layout against the CPU engine and numpy on the tiny random Qwen2.
  CI has no GPU, so it only compiles the backend in an `nvidia/cuda` container.

GPU timings: not measured yet.

Build and measure (Windows with Visual Studio 2022 and CUDA Toolkit 12.x, or Linux):

```bash
pip install -e . --no-build-isolation -Ccmake.define.LLE_CUDA=ON -Ccmake.define.LLE_GPU=OFF
cmake -S . -B build -DLLE_CUDA=ON -DLLE_GPU=OFF && cmake --build build --config Release  # bench_cuda
pytest -q tests/test_cuda_model.py
python scripts/run_cuda_measurements.py --weights qwen_int8.bin --model-dir Qwen2.5-0.5B-Instruct \
    --wikitext test-00000-of-00001.parquet --bench build/Release/bench_cuda.exe
```

The CUDA backend needs an all-INT8 export (`--dtype int8` without
`--fp32-embed`). `run_cuda_measurements.py` writes everything to `results/`,
including Nsight Systems and Nsight Compute captures when `nsys` and `ncu`
are on PATH.

## Speculative decoding

`scripts/spec_decode.py` adds speculative decoding on top of the engine. A cheap
drafter proposes k tokens, the target model checks all of them in one forward
pass (`Model.verify`), keeps the longest prefix that matches its own greedy
choice plus one token of its own, and rolls the KV cache back with
`Model.truncate`. Output is token for token the same as plain greedy decoding;
the tests check that for every drafter and policy, and the benchmark checks it
on every prompt.

Two drafters:

- **Draft model:** Qwen2.5-0.5B-Instruct (INT8) drafting for Qwen2.5-3B-Instruct (INT8).
- **Prompt lookup:** copies the tokens that followed the last matching n-gram in
  the prompt or output so far. No second model.

Two ways to pick k:

- **Fixed:** k = 4 every step.
- **Adaptive (`AdaptiveK`):** before decoding, time one decode step, `verify(n)`
  for n = 2..9 and one draft token on this machine. Each step pick the k that
  maximises expected tokens per second,
  `E(k) / (k * t_draft + t_verify(k + 1))` with `E(k) = (1 - a^(k+1)) / (1 - a)`,
  where `a` is a running estimate of the per-token acceptance rate. k = 0 means
  a plain decode step; it probes k = 1 every 8 steps so it can turn back on.

### Results (Dec 8 2026)

30 real prompts from NVIDIA's [SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench)
qualitative split (3 per category, 10 categories), 64 new tokens each, greedy,
4 threads on a 4-core Intel Xeon (2.3 GHz, AVX-512). Speedup is total greedy
decode time over total speculative decode time. Raw numbers:
[`results/spec_2026-12-08.json`](results/spec_2026-12-08.json).

| | Prompt lookup, k=4 | Prompt lookup, adaptive | 0.5B draft, k=4 | 0.5B draft, adaptive |
|---|---|---|---|---|
| All 30 real prompts | 0.96x | 1.09x | 1.16x | **1.33x** |
| Coding | 0.96x | 1.05x | 1.47x | 1.68x |
| Math | 1.07x | 1.09x | 1.65x | 1.83x |
| QA | 0.89x | 1.04x | 0.94x | 1.20x |
| Prompts slower than greedy | 17 of 30 | 3 of 30 | 4 of 30 | **0 of 30** |
| Same output as greedy | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| 6 random-token prompts | 1.42x | **1.47x** | 1.14x | 1.40x |

What the numbers say:

- **Checking drafts is not free on a CPU.** On a GPU, verifying 5 tokens costs
  about the same as decoding 1 because decode leaves the compute units idle. On
  this CPU `verify(5)` costs 1.8x a decode step, so a fixed k=4 only pays off
  when most drafts are accepted (coding, math) and loses time on open-ended
  prompts.
- **Choosing k per step fixes that.** The adaptive policy drafts long when the
  drafter is on a run and stops drafting when it isn't, so no prompt ran
  slower than greedy.
- **Random-token prompts flatter prompt lookup.** On random token ids the model
  tends to repeat pieces of the prompt back, which prompt lookup predicts
  easily: 1.47x there versus 1.09x on real prompts. This is the reason
  SPEED-Bench exists, and why these numbers use its real prompts only.
- **SPEED-Bench note:** the public `qualitative` split has 880 rows, but 494 of
  them are placeholders ("FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE
  USING SPECDEC_BENCH"); `scripts/bench_spec.py` skips them. The summarization
  category has no real prompts in the public split.

### Few-token kernel

`verify` runs the matmuls on 2 to 16 tokens at once. The prefill GEMM
dequantizes each INT8 tile once per prompt chunk, which is the wrong trade for
a handful of tokens. `gemm_q8_small` keeps each loaded INT8 weight in registers,
widens it to float once and multiplies it into every token's accumulator
(AVX-512: up to 8 tokens per block; AVX2: 2 or 4). On Qwen2.5-3B, median of 9
([`results/verify_kernel_2026-12-08.json`](results/verify_kernel_2026-12-08.json)):

| | decode (1 token) | verify(2) | verify(4) | verify(8) |
|---|---|---|---|---|
| Tiled prefill GEMM | 156 ms | 211 ms | 293 ms | 424 ms |
| Few-token kernel, AVX2 | 162 ms | 227 ms | 288 ms | 326 ms |
| Few-token kernel, AVX-512 | 158 ms | 161 ms | 225 ms | **276 ms** |

Build with AVX-512: `pip install . -C cmake.define.LLE_AVX512=ON`.

Run the benchmark:

```bash
python scripts/bench_spec.py --target models/q3b_int8.bin --draft models/q05_int8.bin \
  --tokenizer <qwen tokenizer.json> --speedbench <qualitative parquet> \
  --per-category 3 --synthetic 6 --new 64 --out results
```

## Build and run

```bash
pip install torch transformers safetensors numpy pybind11 scikit-build-core pytest pyarrow
pip install -e . --no-build-isolation          # builds the llmengine module

python scripts/export_weights.py --model-dir Qwen2.5-0.5B-Instruct --dtype int8 --out qwen_int8.bin
python - <<'EOF'
import numpy as np, llmengine
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen2.5-0.5B-Instruct")
m = llmengine.Model("qwen_int8.bin", threads=4)
ids = np.array(tok("The capital of France is")["input_ids"], dtype=np.int32)
t = int(m.prefill(ids).argmax())
out = [t]
for _ in range(10):
    t = int(m.decode(t).argmax()); out.append(t)
print(tok.decode(out))
EOF
```

Benchmarks and accuracy:

```bash
python scripts/bench.py --model-dir Qwen2.5-0.5B-Instruct --fp32 qwen_fp32.bin --int8 qwen_int8.bin
python scripts/accuracy.py --model-dir Qwen2.5-0.5B-Instruct --wikitext test-00000-of-00001.parquet qwen_fp32.bin qwen_int8.bin
python scripts/profile_decode.py qwen_int8.bin     # fusion on/off, run under perf if you like
```

## Tests

- `tests/cpp/test_kernels.cpp` (GoogleTest): every AVX2 kernel against a scalar
  loop on sizes that are not multiples of 8, 32, 64 or 256; 1 vs 4 threads give
  identical results; all-zero quantization groups give 0, not NaN.
- `tests/test_ops.py`: each kernel against the matching PyTorch op (matmul,
  `scaled_dot_product_attention`, Transformers' `rotate_half`, SiLU).
- `tests/test_model.py`: a tiny random Qwen2 built from a config, compared with
  Transformers layer by layer (the first layer whose PCC drops is where a bug
  is), decode path vs prefill path, and every fusion switch vs the fused path.

- `tests/test_kgen.py`: fusion legality, layout round trip, every generated
  kernel and whole layers against a numpy reference on an OpenCL device.
- `tests/test_gpu_model.py` and `tests/cpp/test_gpu_host.cpp`: the C++ OpenCL
  backend against the CPU engine (fused, unfused, tiled layout, chunked
  prefill, logits for every position), the program binary cache, and the
  manifest parser.
- `tests/test_cuda_model.py`: the CUDA backend against the CPU engine (needs an
  NVIDIA GPU; skipped otherwise).

CI (GitHub Actions) builds the library, runs all suites on PoCL (so no GPU is
needed for correctness), and needs no model download. Bugs found along the way are in [`docs/bugs.md`](docs/bugs.md).
