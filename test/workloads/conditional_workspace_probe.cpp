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
  void prepare(size_t bytes, std::optional<c10::MempoolId_t> pool) {
    for (auto* cache : {&at::cuda::cublas_handle_stream_to_workspace(),
                        &at::cuda::cublaslt_handle_stream_to_workspace()}) {
      pllm::BlasWorkspace::install(*cache, {this, this}, bytes, retained_, allocator_, pool);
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

// Exercise the default-stream keys without a CUDA device. The scope may have no exclusive stream.
bool collects_default_workspace(uintptr_t handle) {
  HostSentinels allocator;
  at::cuda::WorkspaceMapWithMutex cache;
  auto stream = reinterpret_cast<cudaStream_t>(handle);
  pllm::BlasWorkspace::Key key{&allocator, stream};
  auto insert = [&] { return cache.map.try_emplace(key, allocator.allocate(8), 8).first->second.first.get(); };
  auto eager = insert();
  std::atomic<bool> cleared{false};
  pllm::BlasWorkspace::Retained retained;
  const c10::MempoolId_t pool{0, 23};
  std::optional<pllm::PoolSegments> segments{std::in_place};
  {
    pllm::ScopedWorkspaceCache scope(cache, c10::DeviceType::CPU, nullptr, cleared);
    auto captured = insert();
    {
      pllm::ScopedWorkspaceCache nested(cache, c10::DeviceType::CPU, nullptr, cleared, 2, true);
      if (cache.map.count(key)) {
        return false;
      }
    }
    // Model one graph-pool segment and a second key warmed eagerly mid-scope.
    auto& segment = segments->emplace_back();
    segment.device = c10::Device(c10::DeviceType::CPU).index();
    segment.owner_private_pool_id = pool;
    segment.address = reinterpret_cast<uintptr_t>(captured);
    segment.total_size = 8;
    pllm::BlasWorkspace::Key other{&retained, stream};
    auto eager_thread = allocator.allocate(8);
    auto* eager_ptr = eager_thread.get();
    cache.map.try_emplace(other, std::move(eager_thread), 8);
    if (scope.collect(1, false, retained, pool, segments) || !scope.concurrent_default() ||
        captured == eager || cache.map.count(key) || cache.map.at(other).first.get() != eager_ptr ||
        retained.size() != 1 || (*retained.begin())->data.get() != captured) {
      return false;
    }
  }
  return cache.map.at(key).first.get() == eager;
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

// Keep one host thread (and its cuBLAS handle) across warmup and capture.
class ThreadMatmul {
 public:
  std::vector<uintptr_t> run(uintptr_t side, const at::Tensor& left, const at::Tensor& right,
                             at::Tensor out, bool joined, bool clear, bool empty_before_join, bool stream_clear) {
    return submit(side, joined, empty_before_join, out, [&] {
      at::mm_out(out, left, right);
      auto addresses = workspace_addresses();
      if (stream_clear) {
        at::cuda::clearCublasWorkspacesForStream(reinterpret_cast<cudaStream_t>(side));
      } else if (clear) {
        at::cuda::clearCublasWorkspaces();
      }
      return addresses;
    });
  }

  std::vector<uintptr_t> copy(uintptr_t side, const at::Tensor& source, at::Tensor out) {
    return submit(side, true, false, out, [&] {
      out.copy_(source);
      // Inspect the maps without initializing a cuBLAS handle on this cold thread.
      std::vector<uintptr_t> addresses;
      for (auto* cache : {&at::cuda::cublas_handle_stream_to_workspace(),
                          &at::cuda::cublaslt_handle_stream_to_workspace()}) {
        std::shared_lock lock(cache->mutex);
        for (const auto& [key, workspace] : cache->map) {
          if (reinterpret_cast<uintptr_t>(std::get<1>(key)) == side && workspace.first.get()) {
            addresses.push_back(reinterpret_cast<uintptr_t>(workspace.first.get()));
          }
        }
      }
      return addresses;
    });
  }

 private:
  template <class Op>
  std::vector<uintptr_t> submit(uintptr_t side, bool joined, bool empty_before_join, const at::Tensor& out, Op op) {
    auto body = c10::cuda::getCurrentCUDAStream();
    auto stream = c10::cuda::getStreamFromExternal(reinterpret_cast<cudaStream_t>(side), body.device_index());
    c10::cuda::CUDAEvent fork, join;
    if (joined) {
      fork.record(body);
    }
    auto task = std::make_shared<std::packaged_task<std::vector<uintptr_t>()>>([&] {
      c10::cuda::CUDAStreamGuard guard(stream);
      if (empty_before_join) {
        (void)at::empty(out.sizes(), out.options());
      }
      if (joined) {
        fork.block(stream);
      }
      auto rejoin = c10::make_scope_exit([&] {
        if (joined) {
          join.record(stream);
          join.block(body);
        }
      });
      return op();
    });
    auto result = task->get_future();
    worker_.run([task] { (*task)(); });
    return result.get();
  }

  c10::ThreadPool worker_{1};
};

}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  pybind11::class_<Probe>(module, "Probe")
      .def(pybind11::init<>())
      .def("prepare", &Probe::prepare, pybind11::arg("bytes"), pybind11::arg("pool") = std::nullopt)
      .def("alive", &Probe::alive)
      .def("cached_address", &Probe::cached_address)
      .def("scoped_address", &Probe::scoped_address);
  module.def("start_cleanup", [] { pllm::graph_cleanup_thread().run([] {}); });
  module.def("open_blas_workspace", [] { (void)at::cuda::getCurrentCUDABlasHandle(); });
  module.def("workspace_addresses", &workspace_addresses);
  module.def("collects_default_workspace", &collects_default_workspace);
  module.attr("per_thread_stream") = reinterpret_cast<uintptr_t>(cudaStreamPerThread);
  module.def("joined_mm", &joined_mm);
  pybind11::class_<ThreadMatmul>(module, "ThreadMatmul")
      .def(pybind11::init<>())
      .def("run", &ThreadMatmul::run, pybind11::arg("side"), pybind11::arg("left"), pybind11::arg("right"),
           pybind11::arg("out"), pybind11::arg("joined"), pybind11::arg("clear") = false,
           pybind11::arg("empty_before_join") = false, pybind11::arg("stream_clear") = false,
           pybind11::call_guard<pybind11::gil_scoped_release>())
      .def("copy", &ThreadMatmul::copy, pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def("frees", [] { return frees.load(); });
  // Host pool bookkeeping can also run without allocating any pinned memory.
  module.def("begin_host", [](c10::MempoolId_t pool) {
    at::getHostAllocator(at::kCUDA)->begin_allocate_to_pool(pool, [](c10::Stream) { return false; });
  });
  module.def("end_host", [](c10::MempoolId_t pool) {
    at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(pool);
  });
}
