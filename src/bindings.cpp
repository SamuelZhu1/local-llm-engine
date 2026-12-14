#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "kernels.h"
#include "model.h"
#ifdef LLE_GPU
#include "gpu/gpu_model.h"
#endif
#ifdef LLE_CUDA
#include "cuda/cuda_model.h"
#endif

namespace py = pybind11;
using lle::Model;

template <typename T>
using arr = py::array_t<T, py::array::c_style | py::array::forcecast>;

namespace {

py::array_t<float> logits_copy(const Model& m, const float* p) {
  py::array_t<float> out(m.config().vocab);
  std::copy(p, p + m.config().vocab, out.mutable_data());
  return out;
}

// Kernel wrappers so pytest can compare each op with PyTorch.
py::array_t<float> k_gemv_q8(arr<int8_t> q, arr<float> s, arr<float> x, int rows, int cols) {
  py::array_t<float> y(rows);
  lle::gemv_q8(q.data(), s.data(), x.data(), y.mutable_data(), rows, cols);
  return y;
}
py::array_t<float> k_gemv_f32(arr<float> w, arr<float> x, int rows, int cols) {
  py::array_t<float> y(rows);
  lle::gemv_f32(w.data(), x.data(), y.mutable_data(), rows, cols);
  return y;
}
py::array_t<float> k_gemm_q8(arr<int8_t> q, arr<float> s, arr<float> X, int T, int rows, int cols) {
  py::array_t<float> Y({T, rows});
  lle::gemm_q8(q.data(), s.data(), X.data(), Y.mutable_data(), T, rows, cols);
  return Y;
}
py::array_t<float> k_gemm_f32(arr<float> w, arr<float> X, int T, int rows, int cols) {
  py::array_t<float> Y({T, rows});
  lle::gemm_f32(w.data(), X.data(), Y.mutable_data(), T, rows, cols);
  return Y;
}
py::array_t<float> k_swiglu_q8(arr<float> x, arr<int8_t> q, arr<float> s, int inter, int cols, float eps) {
  py::array_t<float> h(inter);
  lle::rmsnorm_swiglu_q8(x.data(), q.data(), s.data(), h.mutable_data(), inter, cols, eps);
  return h;
}
py::array_t<float> k_rope(arr<float> v, arr<float> cos, arr<float> sin) {
  py::array_t<float> out(v.size());
  std::copy(v.data(), v.data() + v.size(), out.mutable_data());
  lle::rope_inplace(out.mutable_data(), static_cast<int>(v.size()), cos.data(), sin.data());
  return out;
}
py::array_t<float> k_attention(arr<float> q, arr<float> k, arr<float> v, float scale) {
  const int hd = static_cast<int>(q.size());
  const int n = static_cast<int>(k.size() / hd);
  py::array_t<float> out(hd);
  lle::attention_online(q.data(), k.data(), v.data(), n, hd, hd, scale, out.mutable_data());
  return out;
}

}  // namespace

PYBIND11_MODULE(llmengine, m) {
  m.doc() = "CPU inference engine for Qwen2-style models";

  py::class_<Model>(m, "Model")
      .def(py::init<const std::string&, int, int>(), py::arg("path"),
           py::arg("threads") = 0, py::arg("max_ctx") = 2048)
      .def("prefill",
           [](Model& self, arr<int32_t> ids) {
             const float* p;
             {
               py::gil_scoped_release nogil;
               p = self.prefill(ids.data(), static_cast<int>(ids.size()));
             }
             return logits_copy(self, p);
           })
      .def("decode",
           [](Model& self, int32_t token) {
             const float* p;
             {
               py::gil_scoped_release nogil;
               p = self.decode(token);
             }
             return logits_copy(self, p);
           })
      .def("prefill_all",
           [](Model& self, arr<int32_t> ids) {
             std::vector<float> v;
             {
               py::gil_scoped_release nogil;
               v = self.prefill_all(ids.data(), static_cast<int>(ids.size()));
             }
             const py::ssize_t n = ids.size(), V = self.config().vocab;
             py::array_t<float> out({n, V});
             std::copy(v.begin(), v.end(), out.mutable_data());
             return out;
           })
      .def("reset", &Model::reset)
      .def("next_token",
           [](Model& self, arr<int32_t> ids) {
             py::gil_scoped_release nogil;
             return self.next_token(ids.data(), static_cast<int>(ids.size()));
           })
      .def("verify",
           [](Model& self, arr<int32_t> ids) {
             const int n = static_cast<int>(ids.size());
             py::array_t<int32_t> out(n);
             int32_t* o = out.mutable_data();
             {
               py::gil_scoped_release nogil;
               self.verify(ids.data(), n, o);
             }
             return out;
           })
      .def("truncate", &Model::truncate)
      .def_property_readonly_static("max_verify", [](py::object) { return Model::kMaxVerify; })
      .def_property_readonly("pos", &Model::pos)
      .def_property_readonly("quantized", &Model::quantized)
      .def_property_readonly("weight_bytes", &Model::weight_bytes)
      .def_property_readonly("vocab", [](const Model& s) { return s.config().vocab; })
      .def_readwrite("fuse_norm", &Model::fuse_norm)
      .def_readwrite("fuse_swiglu", &Model::fuse_swiglu)
      .def_readwrite("small_batch_kernel", &Model::small_batch_kernel)
      .def_property(
          "fused", [](const Model& s) { return s.fuse_norm && s.fuse_swiglu; },
          [](Model& s, bool v) { s.fuse_norm = v; s.fuse_swiglu = v; })
      .def_readwrite("trace", &Model::trace)
      .def("get_trace", [](const Model& self) {
        py::list out;
        const int H = self.config().hidden;
        for (const auto& t : self.trace_) {
          py::array_t<float> a({static_cast<py::ssize_t>(t.size() / H), static_cast<py::ssize_t>(H)});
          std::copy(t.begin(), t.end(), a.mutable_data());
          out.append(a);
        }
        return out;
      });

#ifdef LLE_GPU
  m.attr("has_gpu") = true;
  py::class_<lle::GpuModel>(m, "GpuModel")
      .def(py::init([](const std::string& path, const std::string& kernels, int device, int max_ctx,
                       int max_chunk, bool profile) {
             lle::GpuOptions o;
             o.device_index = device;
             o.max_ctx = max_ctx;
             o.max_chunk = max_chunk;
             o.profile = profile;
             return std::make_unique<lle::GpuModel>(path, kernels, o);
           }),
           py::arg("path"), py::arg("kernels"), py::arg("device") = -1, py::arg("max_ctx") = 2048,
           py::arg("max_chunk") = 256, py::arg("profile") = false)
      .def("prefill",
           [](lle::GpuModel& self, arr<int32_t> ids) {
             const float* p;
             {
               py::gil_scoped_release nogil;
               p = self.prefill(ids.data(), static_cast<int>(ids.size()));
             }
             py::array_t<float> out(self.vocab());
             std::copy(p, p + self.vocab(), out.mutable_data());
             return out;
           })
      .def("decode",
           [](lle::GpuModel& self, int32_t token) {
             const float* p;
             {
               py::gil_scoped_release nogil;
               p = self.decode(token);
             }
             py::array_t<float> out(self.vocab());
             std::copy(p, p + self.vocab(), out.mutable_data());
             return out;
           })
      .def("prefill_all",
           [](lle::GpuModel& self, arr<int32_t> ids) {
             std::vector<float> v;
             {
               py::gil_scoped_release nogil;
               v = self.prefill_all(ids.data(), static_cast<int>(ids.size()));
             }
             const py::ssize_t n = ids.size(), V = self.vocab();
             py::array_t<float> out({n, V});
             std::copy(v.begin(), v.end(), out.mutable_data());
             return out;
           })
      .def("reset", &lle::GpuModel::reset)
      .def_property_readonly("pos", &lle::GpuModel::pos)
      .def_property_readonly("vocab", &lle::GpuModel::vocab)
      .def_property_readonly("device_name", &lle::GpuModel::device_name)
      .def_property_readonly("fused", &lle::GpuModel::fused)
      .def_property_readonly("launches_per_token", &lle::GpuModel::launches_per_token)
      .def_property_readonly("decode_weight_bytes", &lle::GpuModel::decode_weight_bytes)
      .def_property_readonly("programs_from_cache", &lle::GpuModel::programs_from_cache)
      .def("set_profile", &lle::GpuModel::set_profile)
      .def("clear_times", &lle::GpuModel::clear_times)
      .def("kernel_times", [](const lle::GpuModel& self) {
        py::dict d;
        for (const auto& [name, t] : self.kernel_times()) d[py::str(name)] = py::make_tuple(t.total_us, t.calls);
        return d;
      })
      .def("copy_bandwidth_gbs", &lle::GpuModel::copy_bandwidth_gbs, py::arg("bytes") = size_t(256) << 20,
           py::arg("runs") = 10);
#else
  m.attr("has_gpu") = false;
#endif

#ifdef LLE_CUDA
  m.attr("has_cuda") = true;
  py::enum_<lle::MatvecLayout>(m, "MatvecLayout")
      .value("warp_row", lle::MatvecLayout::kWarpRow)
      .value("thread_row", lle::MatvecLayout::kThreadRow)
      .value("thread_tiled", lle::MatvecLayout::kThreadTiled);
  auto vec_out = [](const float* p, int n) {
    py::array_t<float> out(n);
    std::copy(p, p + n, out.mutable_data());
    return out;
  };
  py::class_<lle::CudaModel>(m, "CudaModel")
      .def(py::init([](const std::string& path, int device, int max_ctx, int max_chunk, bool fused,
                       bool graph, bool prefill_cublas, lle::MatvecLayout layout) {
             lle::CudaOptions o;
             o.device = device;
             o.max_ctx = max_ctx;
             o.max_chunk = max_chunk;
             o.fused = fused;
             o.graph = graph;
             o.prefill_cublas = prefill_cublas;
             o.layout = layout;
             return std::make_unique<lle::CudaModel>(path, o);
           }),
           py::arg("path"), py::arg("device") = 0, py::arg("max_ctx") = 2048, py::arg("max_chunk") = 512,
           py::arg("fused") = true, py::arg("graph") = true, py::arg("prefill_cublas") = true,
           py::arg("layout") = lle::MatvecLayout::kWarpRow)
      .def("prefill",
           [vec_out](lle::CudaModel& self, arr<int32_t> ids) {
             const float* p;
             {
               py::gil_scoped_release nogil;
               p = self.prefill(ids.data(), static_cast<int>(ids.size()));
             }
             return vec_out(p, self.vocab());
           })
      .def("decode",
           [vec_out](lle::CudaModel& self, int32_t token) {
             const float* p;
             {
               py::gil_scoped_release nogil;
               p = self.decode(token);
             }
             return vec_out(p, self.vocab());
           })
      .def("prefill_all",
           [](lle::CudaModel& self, arr<int32_t> ids) {
             std::vector<float> v;
             {
               py::gil_scoped_release nogil;
               v = self.prefill_all(ids.data(), static_cast<int>(ids.size()));
             }
             const py::ssize_t n = ids.size(), V = self.vocab();
             py::array_t<float> out({n, V});
             std::copy(v.begin(), v.end(), out.mutable_data());
             return out;
           })
      .def("generate_greedy",
           [](lle::CudaModel& self, int32_t first, int n) {
             py::gil_scoped_release nogil;
             return self.generate_greedy(first, n);
           })
      .def("time_decode",
           [](lle::CudaModel& self, int32_t first, int n, int runs) {
             py::gil_scoped_release nogil;
             return self.time_decode(first, n, runs).ms;
           },
           py::arg("first"), py::arg("n"), py::arg("runs") = 10)
      .def("time_prefill",
           [](lle::CudaModel& self, arr<int32_t> ids, int runs) {
             const int n = static_cast<int>(ids.size());
             py::gil_scoped_release nogil;
             return self.time_prefill(ids.data(), n, runs).ms;
           },
           py::arg("ids"), py::arg("runs") = 10)
      .def("matvec_bandwidth_gbs", &lle::CudaModel::matvec_bandwidth_gbs, py::arg("layout"),
           py::arg("iters") = 200, py::arg("runs") = 5)
      .def("copy_bandwidth_gbs", &lle::CudaModel::copy_bandwidth_gbs, py::arg("bytes") = size_t(256) << 20,
           py::arg("runs") = 10)
      .def("test_matvec",
           [](lle::CudaModel& self, int layer, lle::MatvecLayout layout, arr<float> x) {
             std::vector<float> xv(x.data(), x.data() + x.size());
             auto y = self.test_matvec(layer, layout, xv);
             py::array_t<float> out(static_cast<py::ssize_t>(y.size()));
             std::copy(y.begin(), y.end(), out.mutable_data());
             return out;
           })
      .def("reset", &lle::CudaModel::reset)
      .def_property_readonly("pos", &lle::CudaModel::pos)
      .def_property_readonly("vocab", &lle::CudaModel::vocab)
      .def_property_readonly("device_name", &lle::CudaModel::device_name)
      .def_property_readonly("device_bytes", &lle::CudaModel::device_bytes)
      .def_property_readonly("decode_weight_bytes", &lle::CudaModel::decode_weight_bytes)
      .def_property_readonly("peak_bandwidth_gbs", &lle::CudaModel::peak_bandwidth_gbs)
      .def_property_readonly("launches_per_token", &lle::CudaModel::launches_per_token)
      .def_property("fused", &lle::CudaModel::fused, &lle::CudaModel::set_fused)
      .def_property("graph", &lle::CudaModel::graph, &lle::CudaModel::set_graph)
      .def_property("prefill_cublas", &lle::CudaModel::prefill_cublas, &lle::CudaModel::set_prefill_cublas)
      .def_property("layout", &lle::CudaModel::layout, &lle::CudaModel::set_layout);
#else
  m.attr("has_cuda") = false;
#endif

  py::module_ k = m.def_submodule("kernels", "raw kernels for testing");
  k.attr("GROUP") = lle::kGroup;
  k.def("set_block", [](int b) { lle::small_block = b; });
  k.def("set_avx512", [](bool on) { lle::use_avx512 = on; });
#if defined(__AVX512F__)
  k.attr("HAS_AVX512") = true;
#else
  k.attr("HAS_AVX512") = false;
#endif
  k.def("gemv_q8", &k_gemv_q8);
  k.def("gemv_f32", &k_gemv_f32);
  k.def("gemm_q8", &k_gemm_q8);
  k.def("gemm_q8_small", [](arr<int8_t> q, arr<float> s, arr<float> X, int T, int rows, int cols) {
    py::array_t<float> Y({T, rows});
    lle::gemm_q8_small(q.data(), s.data(), X.data(), Y.mutable_data(), T, rows, cols);
    return Y;
  });
  k.def("gemm_f32", &k_gemm_f32);
  k.def("rmsnorm_swiglu_q8", &k_swiglu_q8);
  k.def("rope", &k_rope);
  k.def("attention", &k_attention);
}
