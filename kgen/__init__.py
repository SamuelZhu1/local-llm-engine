"""kgen: a small compiler that turns the engine's Qwen2 layer into fused,
schedule-specialised OpenCL C kernels plus a launch program for the C++ host.

Pipeline: model config -> graph IR -> fusion pass -> layout pass ->
schedule (default or autotuned) -> OpenCL C codegen -> kernels/*.cl + manifest.json
"""
