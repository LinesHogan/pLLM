// Exercise the production ownership code with host sentinels in Torch's real
// process-wide cuBLAS maps. Neither a CUDA device nor a fake cache is involved.
#include "../../pllm/execution/conditional_worker.h"
#include <ATen/core/CachingHostAllocator.h>
#include <atomic>
#include <pybind11/stl.h>

namespace {
std::atomic<int> frees{0};

struct HostSentinels : c10::Allocator {
  c10::DataPtr allocate(size_t bytes) override {
    auto* data = new uint8_t[bytes];
    std::fill_n(data, bytes, 71);
    return {data, data, [](void* p) {
      ++frees;
      delete[] static_cast<uint8_t*>(p);
    }, c10::DeviceType::CPU};
  }

  void copy_data(void* dst, const void* src, size_t size) const override {
    default_copy_data(dst, src, size);
  }
};

class Probe {
 public:
  void prepare(size_t bytes) {
    for (auto* cache : {&at::cuda::cublas_handle_stream_to_workspace(),
                        &at::cuda::cublaslt_handle_stream_to_workspace()}) {
      pllm::BlasWorkspace::install(*cache, {this, this}, bytes, retained_, allocator_);
    }
  }

  bool alive() {
    return std::all_of(retained_.begin(), retained_.end(), [](const auto& allocation) {
      return *static_cast<uint8_t*>(allocation->data.get()) == 71;
    });
  }

 private:
  HostSentinels allocator_;
  pllm::BlasWorkspace::Retained retained_;
};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  pybind11::class_<Probe>(module, "Probe")
      .def(pybind11::init<>())
      .def("prepare", &Probe::prepare)
      .def("alive", &Probe::alive);
  module.def("start_cleanup", [] { pllm::graph_cleanup_thread().run([] {}); });
  module.def("open_blas_workspace", [] { (void)at::cuda::getCurrentCUDABlasHandle(); });
  module.def("workspace_addresses", [] {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    std::vector<uintptr_t> addresses;
    for (auto* cache : {&at::cuda::cublas_handle_stream_to_workspace(),
                        &at::cuda::cublaslt_handle_stream_to_workspace()}) {
      std::shared_lock lock(cache->mutex);
      for (const auto& [key, workspace] : cache->map) {
        if (std::get<1>(key) == stream && workspace.second) {
          addresses.push_back(reinterpret_cast<uintptr_t>(workspace.first.get()));
        }
      }
    }
    return addresses;
  });
  module.def("frees", [] { return frees.load(); });
  // Host pool bookkeeping can also run without allocating any pinned memory.
  module.def("begin_host", [](c10::MempoolId_t pool) {
    at::getHostAllocator(at::kCUDA)->begin_allocate_to_pool(pool, [](c10::Stream) { return false; });
  });
  module.def("end_host", [](c10::MempoolId_t pool) {
    at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(pool);
  });
}
