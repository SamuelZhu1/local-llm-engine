"""A small pyopencl runner for compiled programs and single kernels.

Used by the tests (whole layers on PoCL against a numpy reference) and by the
autotuner (one kernel at a time with profiling events). The engine itself
runs the same manifest from C++ (src/gpu/).
"""
import os

import numpy as np

try:
    import pyopencl as cl
except ImportError:  # pragma: no cover
    cl = None


def pick_device(index=None):
    """GPU first, then anything (PoCL's CPU device in CI). KGEN_DEVICE=<n>
    picks by index in the flattened platform/device list."""
    if cl is None:
        raise RuntimeError("pyopencl is not installed")
    devs = [d for p in cl.get_platforms() for d in p.get_devices()]
    if not devs:
        raise RuntimeError("no OpenCL devices")
    if index is None and os.environ.get("KGEN_DEVICE"):
        index = int(os.environ["KGEN_DEVICE"])
    if index is not None:
        return devs[index]
    gpus = [d for d in devs if d.type & cl.device_type.GPU]
    return (gpus or devs)[0]


def device_name(dev) -> str:
    return f"{dev.name.strip()} ({dev.platform.name.strip()})"


class Runner:
    def __init__(self, device=None, profile=False):
        self.dev = device or pick_device()
        self.ctx = cl.Context([self.dev])
        props = cl.command_queue_properties.PROFILING_ENABLE if profile else 0
        self.queue = cl.CommandQueue(self.ctx, properties=props)
        self.bufs = {}
        self.kernels = {}

    # -- buffers --
    def put(self, name, arr):
        arr = np.ascontiguousarray(arr)
        if arr.dtype == np.float64:
            raise TypeError(f"{name}: float64 array, the kernels expect float32")
        mf = cl.mem_flags
        self.bufs[name] = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=arr)

    def get(self, name, dtype, count):
        out = np.empty(count, dtype=dtype)
        cl.enqueue_copy(self.queue, out, self.bufs[name])
        return out

    # -- kernels --
    def build(self, spec, options=""):
        prg = cl.Program(self.ctx, spec.source).build(options=options)
        k = getattr(prg, spec.name)
        self.kernels[spec.name] = (spec, k)
        return k

    def kernel_info(self, spec):
        _, k = self.kernels[spec.name]
        info = cl.kernel_work_group_info
        return {
            "max_wg": int(k.get_work_group_info(info.WORK_GROUP_SIZE, self.dev)),
            "private_mem": int(k.get_work_group_info(info.PRIVATE_MEM_SIZE, self.dev)),
            "local_mem": int(k.get_work_group_info(info.LOCAL_MEM_SIZE, self.dev)),
        }

    def launch(self, spec, bind, scalars, layer=None, wait=False):
        _, k = self.kernels[spec.name]
        args = []
        for a, kind in spec.args:
            b = bind[a]
            if kind == "int":
                args.append(np.int32(scalars[b]))
            else:
                if b.startswith("L."):
                    b = f"{layer}.{b[2:]}"
                args.append(self.bufs[b])
        k.set_args(*args)
        ev = cl.enqueue_nd_range_kernel(self.queue, k, spec.global_size(scalars["T"]), spec.local)
        if wait:
            ev.wait()
        return ev

    def run_program(self, prog, mode, T, pos0, max_ctx, layers=None):
        """Runs one forward chunk of a compiled Program (see compile.py)."""
        for spec in prog.kernels.values():
            if spec.name not in self.kernels:
                self.build(spec)
        scalars = {"T": T, "pos0": pos0, "max_ctx": max_ctx, "Tm1": T - 1, "zero": 0}
        p = prog.programs[mode]
        n_layers = prog.cfg.n_layers if layers is None else layers
        for ln in p["pre"]:
            self.launch(prog.kernels[ln["kernel"]], ln["bind"], scalars)
        for layer in range(n_layers):
            for ln in p["layer"]:
                self.launch(prog.kernels[ln["kernel"]], ln["bind"], scalars, layer)
        for ln in p["post"]:
            self.launch(prog.kernels[ln["kernel"]], ln["bind"], scalars)
        self.queue.finish()

    def time_kernel(self, spec, bind, scalars, runs=20, warmup=3):
        """Median kernel time in microseconds from profiling events."""
        for _ in range(warmup):
            self.launch(spec, bind, scalars, layer=0)
        self.queue.finish()
        times = []
        for _ in range(runs):
            ev = self.launch(spec, bind, scalars, layer=0, wait=True)
            times.append((ev.profile.end - ev.profile.start) / 1e3)
        return float(np.median(times))
