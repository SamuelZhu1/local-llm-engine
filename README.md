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

CI (GitHub Actions) builds the library, runs both suites, and needs no model
download. Bugs found along the way are in [`docs/bugs.md`](docs/bugs.md).
