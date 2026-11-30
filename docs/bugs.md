# Bugs found while building

## 1. RoPE base silently fell back to 10,000 (export script)

**Symptom.** On the tiny random Qwen2 model used in CI, the per-layer trace
test failed at layer 0: token 0 matched PyTorch exactly (error 1e-7), but every
later token was off by about 1e-3, growing with position. The real
Qwen2.5-0.5B checkpoint matched to PCC 0.9999999999, so the kernels looked fine.

**Cause.** Newer Transformers versions save `rope_theta` inside a
`rope_parameters` dict in `config.json` instead of at the top level. The export
script read `cfg.get("rope_theta", 10000.0)`, so the tiny model's 1,000,000 base
silently became 10,000. Position 0 has a rotation angle of 0 for any base, which
is why the first token still matched. The real checkpoint's config was written
by an older Transformers version with the key at the top level, so it hid the bug.

**Fix.** Read `rope_theta` from either place and fail loudly if neither has it.
A wrong RoPE base would have quietly degraded long prompts on any model saved
by a newer Transformers version.

## 2. Accuracy script ran out of memory

**Symptom.** The first WikiText-2 run was killed by the kernel after 2 minutes.

**Cause.** It kept PyTorch's logits for every window to compare later:
32 windows x 512 positions x 151,936 vocab x 4 bytes is about 10 GB.

**Fix.** Score each window against every backend, then drop it.

## 3. Unfused decode SwiGLU was single-threaded (found while measuring fusion)

The unfused decode path applies SiLU(gate) * up in a separate loop over 4,864
values, outside any OpenMP region. Part of the fused kernel's speed-up comes
from doing that work inside the threaded matvec instead. Kept as is on
purpose, since it is what an unfused pipeline does, but noted so the fusion
numbers are read correctly.
