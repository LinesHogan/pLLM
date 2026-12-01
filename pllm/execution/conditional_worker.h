// Own the stream and library scratch used by a CUDA graph's conditional bodies.
#pragma once

#include <ATen/cuda/CUDAContextLight.h>
#include <c10/core/thread_pool.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/ScopeExit.h>
#include <pybind11/pybind11.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_set>

namespace pllm {

// Each cache entry and the graph own the same allocation. A cache clear can
// discard its reference on any thread, including the one executing the body.
struct BlasWorkspace {
  using Owner = std::shared_ptr<BlasWorkspace>;
  using Key = std::tuple<void*, void*>;

  using Retained = std::unordered_set<Owner>;

  c10::DataPtr data;
  std::atomic<bool> cached{true};

  static void drop(void* context) {
    std::unique_ptr<Owner> entry(static_cast<Owner*>(context));
    (*entry)->cached = false;
  }

  static Owner retain(c10::DataPtr& entry, Retained& retained) {
    if (entry.get_deleter() == drop) {
      return *retained.insert(*static_cast<Owner*>(entry.get_context())).first;
    }
    auto owner = std::make_shared<BlasWorkspace>();
    auto context = std::make_unique<Owner>(owner);
    retained.insert(owner);
    owner->data = std::move(entry);
    entry = c10::DataPtr(owner->data.get(), context.release(), drop, owner->data.device());
    return owner;
  }

  static Owner install(at::cuda::WorkspaceMapWithMutex& cache, Key key, size_t bytes,
                       Retained& retained, c10::Allocator& allocator) {
    std::unique_lock lock(cache.mutex);
    auto it = cache.map.find(key);
    if (it == cache.map.end() || it->second.second < bytes) {
      lock.unlock();
      auto allocation = allocator.allocate(bytes);
      lock.lock();
      it = cache.map.insert_or_assign(key, std::make_pair(std::move(allocation), bytes)).first;
    }
    return retain(it->second.first, retained);
  }
};

struct WorkspaceUse {
  BlasWorkspace::Owner blas, lt;
  size_t blas_bytes, lt_bytes;

  bool ready() const {
    return blas->cached && lt->cached &&
        at::cuda::getChosenWorkspaceSize() <= blas_bytes &&
        at::cuda::getCUDABlasLtWorkspaceSize() <= lt_bytes;
  }

  void check() const {
    TORCH_CHECK(ready(), "BLAS workspace cache changed inside a captured operator; retry graph capture");
  }
};

// CUDA can invoke release after static destructors have started. The process
// reclaims this worker; atexit must neither destroy nor join it.
inline c10::ThreadPool& graph_cleanup_thread() {
  static auto* pool = new c10::ThreadPool(1);
  return *pool;
}

class ConditionalWorker : public std::enable_shared_from_this<ConditionalWorker> {
 public:
  uintptr_t stream() {
    if (!stream_) {
      C10_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    return reinterpret_cast<uintptr_t>(stream_);
  }

  void retain_graph() {
    cudaStreamCaptureStatus status;
    unsigned long long capture_id;
    cudaGraph_t graph;
    device_ = c10::cuda::current_device();
    C10_CUDA_CHECK(cudaStreamGetCaptureInfo(
        c10::cuda::getCurrentCUDAStream(), &status, &capture_id, &graph));
    TORCH_CHECK(status == cudaStreamCaptureStatusActive, "Expected a capturing CUDA stream");
    if (last_capture_id_ == capture_id) {
      return;
    }
    // CUDA carries this reference into the executable, including launches still in
    // flight at reset. The destruction callback itself may not call CUDA APIs.
    auto reference = std::make_unique<GraphReference>(shared_from_this());
    cudaUserObject_t object;
    C10_CUDA_CHECK(cudaUserObjectCreate(
        &object, reference.get(), GraphReference::release, 1, cudaUserObjectNoDestructorSync));
    reference.release();
    auto result = cudaGraphRetainUserObject(graph, object, 1, cudaGraphUserObjectMove);
    if (result != cudaSuccess) {
      C10_CUDA_CHECK_WARN(cudaUserObjectRelease(object));
      C10_CUDA_CHECK(result);
    }
    last_capture_id_ = capture_id;
  }

  WorkspaceUse prepare_workspaces() {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    cublasHandle_t handle;
    cublasLtHandle_t lt_handle;
    {
      // A cold thread's handle reservation can allocate directly in cuBLAS.
      // These lookups skip stream/workspace setup. Restore the caller's mode
      // before installing the graph-owned workspaces on the capturing stream.
      c10::cuda::CUDAStreamCaptureModeGuard guard(cudaStreamCaptureModeRelaxed);
      handle = at::cuda::getCurrentCUDABlasHandle(false);
      lt_handle = at::cuda::getCurrentCUDABlasLtHandle();
    }
    auto& allocator = *c10::cuda::CUDACachingAllocator::get();
    auto blas_bytes = at::cuda::getChosenWorkspaceSize();
    auto lt_bytes = at::cuda::getCUDABlasLtWorkspaceSize();
    auto blas = BlasWorkspace::install(at::cuda::cublas_handle_stream_to_workspace(),
        {handle, stream}, blas_bytes, allocations_, allocator);
    auto lt = BlasWorkspace::install(at::cuda::cublaslt_handle_stream_to_workspace(),
        {lt_handle, stream}, lt_bytes, allocations_, allocator);
    return {blas, lt, blas_bytes, lt_bytes};
  }

  void collect_workspaces(uintptr_t stream) {
    auto body = reinterpret_cast<cudaStream_t>(stream);
    collect(at::cuda::cublas_handle_stream_to_workspace(), body);
    collect(at::cuda::cublaslt_handle_stream_to_workspace(), body);
  }

  ~ConditionalWorker() {
    c10::cuda::OptionalCUDAGuard guard(device_);
    if (stream_) {
      at::cuda::clearCublasWorkspacesForStream(stream_);
    }
    allocations_.clear();
    if (stream_) {
      C10_CUDA_CHECK_WARN(cudaStreamDestroy(stream_));
    }
  }

 private:
  struct GraphReference {
    explicit GraphReference(std::shared_ptr<ConditionalWorker> worker)
        : worker(std::move(worker)) {
      // Start the cleanup thread on the capturing thread, outside the CUDA callback.
      (void)graph_cleanup_thread();
    }

    static void CUDART_CB release(void* ptr) {
      graph_cleanup_thread().run([ptr] { delete static_cast<GraphReference*>(ptr); });
    }

    std::shared_ptr<ConditionalWorker> worker;
  };

  void collect(at::cuda::WorkspaceMapWithMutex& cache, cudaStream_t body) {
    std::unique_lock lock(cache.mutex);
    for (auto it = cache.map.begin(); it != cache.map.end();) {
      if (std::get<1>(it->first) != body) {
        ++it;
        continue;
      }
      auto& entry = it->second.first;
      BlasWorkspace::retain(entry, allocations_);
      // Only our exclusive stream may keep its cache entry between branches.
      // Torch destroys its native conditional child stream at end-of-node.
      if (body == stream_) {
        ++it;
      } else {
        it = cache.map.erase(it);
      }
    }
  }

  std::optional<c10::DeviceIndex> device_;
  cudaStream_t stream_ = nullptr;
  std::optional<unsigned long long> last_capture_id_;
  BlasWorkspace::Retained allocations_;
};

// The native allocator consults the capture filter before returning a block,
// including when an opaque C++ operator bypasses the Python dispatcher. Once
// a cache entry is gone, only refresh() may allocate its replacement.
class WorkspaceScope {
 public:
  explicit WorkspaceScope(std::shared_ptr<ConditionalWorker> worker)
      : worker_(std::move(worker)), stream_(c10::cuda::getCurrentCUDAStream()),
        native_(c10::cuda::CUDACachingAllocator::get()->name() == "native"),
        parent_(active_) {
    prepare();
    active_ = this;
  }

  void refresh() {
    if (active_ == this && c10::cuda::getCurrentCUDAStream().stream() == stream_ && !use_.ready()) {
      prepare();
    }
  }

  static void check_allocation(cudaStream_t stream) {
    if (active_ && active_->stream_ == stream) {
      active_->use_.check();
    }
  }

  void check() const {
    // cudaMallocAsync has no routing filter. Validate opaque ATen calls at
    // their boundary as well as retaining the preinstalled allocations.
    if (active_ == this && !native_) {
      use_.check();
    }
  }

  void close() {
    if (active_ == this) {
      active_ = parent_;
    }
  }

  ~WorkspaceScope() { close(); }

 private:
  void prepare() {
    auto previous = std::exchange(active_, nullptr);
    auto resume = c10::make_scope_exit([previous] { active_ = previous; });
    use_ = worker_->prepare_workspaces();
  }

  std::shared_ptr<ConditionalWorker> worker_;
  cudaStream_t stream_;
  bool native_;
  WorkspaceUse use_;
  WorkspaceScope* parent_;
  inline static thread_local WorkspaceScope* active_ = nullptr;
};

}  // namespace pllm

inline void bind_conditional_worker(pybind11::module_& module) {
  using pllm::ConditionalWorker;
  pybind11::class_<pllm::WorkspaceScope>(module, "WorkspaceScope")
      .def("refresh", &pllm::WorkspaceScope::refresh)
      .def("check", &pllm::WorkspaceScope::check)
      .def("close", &pllm::WorkspaceScope::close);
  pybind11::class_<ConditionalWorker, std::shared_ptr<ConditionalWorker>>(module, "Worker")
      .def(pybind11::init<>())
      .def("stream", &ConditionalWorker::stream)
      .def("retain_graph", &ConditionalWorker::retain_graph)
      .def("workspaces", [](std::shared_ptr<ConditionalWorker> worker) {
        return std::make_unique<pllm::WorkspaceScope>(std::move(worker));
      })
      .def("collect_workspaces", &ConditionalWorker::collect_workspaces);
}
