// Exercise Torch's real workspace maps with host sentinels and captured CUDA GEMMs.
#include "../../pllm/execution/conditional_worker.h"
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/mm.h>
#include <c10/cuda/CUDAEvent.h>
#include <torch/csrc/utils/pybind.h>
#include <atomic>
#include <future>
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

  uintptr_t cached_address() {
    auto& cache = at::cuda::cublas_handle_stream_to_workspace();
    std::shared_lock lock(cache.mutex);
    auto it = cache.map.find({this, this});
    return it == cache.map.end() ? 0 : reinterpret_cast<uintptr_t>(it->second.first.get());
  }

  uintptr_t scoped_address(bool clear, bool fail) {
    auto& cache = at::cuda::cublas_handle_stream_to_workspace();
    std::atomic<bool> cleared{false};
    pllm::ScopedWorkspaceCache scope(cache, c10::DeviceType::CPU, nullptr, cleared);
    auto owner = scope.install(this, reinterpret_cast<cudaStream_t>(this), 8, retained_, allocator_);
    if (clear) {
      at::cuda::clearCublasWorkspaces();
      // Reinstallation during the same scope must never resurrect a cleared eager entry.
      owner = scope.install(this, reinterpret_cast<cudaStream_t>(this), 8, retained_, allocator_);
    }
    TORCH_CHECK(!fail, "body failed");
    return reinterpret_cast<uintptr_t>(owner->data.get());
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

std::vector<uintptr_t> workspace_addresses() {
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  std::vector<uintptr_t> addresses;
  auto lookup = [&](at::cuda::WorkspaceMapWithMutex& cache, void* handle) {
    std::shared_lock lock(cache.mutex);
    auto it = cache.map.find({handle, stream});
    if (it != cache.map.end() && it->second.second) {
      addresses.push_back(reinterpret_cast<uintptr_t>(it->second.first.get()));
    }
  };
  lookup(at::cuda::cublas_handle_stream_to_workspace(), at::cuda::getCurrentCUDABlasHandle(false));
  lookup(at::cuda::cublaslt_handle_stream_to_workspace(), at::cuda::getCurrentCUDABlasLtHandle());
  return addresses;
}

std::vector<uintptr_t> joined_mm(uintptr_t side, const at::Tensor& left,
                                 const at::Tensor& right, at::Tensor out, bool raw, bool stream_clear) {
  auto body = c10::cuda::getCurrentCUDAStream();
  auto stream = c10::cuda::getStreamFromExternal(reinterpret_cast<cudaStream_t>(side), body.device_index());
  c10::cuda::CUDAEvent fork, join;
  fork.record(body);
  fork.block(stream);
  c10::cuda::CUDAStreamGuard guard(stream);
  auto rejoin = c10::make_scope_exit([&] {
    join.record(stream);
    join.block(body);
  });
  if (raw) {
    (void)at::cuda::getCurrentCUDABlasHandle();
    if (stream_clear) {
      at::cuda::clearCublasWorkspacesForStream(stream.stream());
    } else {
      at::cuda::clearCublasWorkspaces();
    }
    return {};
  }
  auto temporary = at::empty(out.sizes(), out.options());
  at::mm_out(temporary, left, right);
  out.copy_(temporary);
  auto addresses = workspace_addresses();
  at::cuda::clearCublasWorkspaces();
  return addresses;
}

// The pool keeps the same std::thread (and its cuBLAS handle) for eager
// warmup and capture. Only the submitting thread forks and rejoins the stream.
class ThreadMatmul {
 public:
  std::vector<uintptr_t> run(uintptr_t side, const at::Tensor& left, const at::Tensor& right,
                             at::Tensor out, bool joined) {
    auto body = c10::cuda::getCurrentCUDAStream();
    auto stream = c10::cuda::getStreamFromExternal(reinterpret_cast<cudaStream_t>(side), body.device_index());
    c10::cuda::CUDAEvent fork, join;
    if (joined) {
      fork.record(body);
      fork.block(stream);
    }
    auto rejoin = c10::make_scope_exit([&] {
      if (joined) {
        join.record(stream);
        join.block(body);
      }
    });
    auto gemm = std::make_shared<std::packaged_task<std::vector<uintptr_t>()>>([&] {
      c10::cuda::CUDAStreamGuard guard(stream);
      at::mm_out(out, left, right);
      auto addresses = workspace_addresses();
      if (joined) {
        at::cuda::clearCublasWorkspaces();
      }
      return addresses;
    });
    auto result = gemm->get_future();
    worker_.run([gemm] { (*gemm)(); });
    return result.get();
  }

 private:
  c10::ThreadPool worker_{1};
};

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  pybind11::class_<Probe>(module, "Probe")
      .def(pybind11::init<>())
      .def("prepare", &Probe::prepare)
      .def("alive", &Probe::alive)
      .def("cached_address", &Probe::cached_address)
      .def("scoped_address", &Probe::scoped_address);
  module.def("start_cleanup", [] { pllm::graph_cleanup_thread().run([] {}); });
  module.def("open_blas_workspace", [] { (void)at::cuda::getCurrentCUDABlasHandle(); });
  module.def("workspace_addresses", &workspace_addresses);
  module.def("joined_mm", &joined_mm);
  pybind11::class_<ThreadMatmul>(module, "ThreadMatmul")
      .def(pybind11::init<>())
      .def("run", &ThreadMatmul::run, pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def("frees", [] { return frees.load(); });
  // Host pool bookkeeping can also run without allocating any pinned memory.
  module.def("begin_host", [](c10::MempoolId_t pool) {
    at::getHostAllocator(at::kCUDA)->begin_allocate_to_pool(pool, [](c10::Stream) { return false; });
  });
  module.def("end_host", [](c10::MempoolId_t pool) {
    at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(pool);
  });
}
