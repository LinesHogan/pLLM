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

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

  static Owner share(c10::DataPtr& entry) {
    if (entry.get_deleter() == drop) {
      return *static_cast<Owner*>(entry.get_context());
    }
    auto owner = std::make_shared<BlasWorkspace>();
    auto context = std::make_unique<Owner>(owner);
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
    return *retained.insert(share(it->second.first)).first;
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

using StreamWorkspaces = std::unordered_map<cudaStream_t, WorkspaceUse>;
using CachedWorkspaces = std::vector<std::pair<cudaStream_t, BlasWorkspace::Owner>>;

inline auto workspace_caches() {
  return std::array{&at::cuda::cublas_handle_stream_to_workspace(),
                    &at::cuda::cublaslt_handle_stream_to_workspace()};
}

// CUDA can invoke release after static destructors have started. The process
// reclaims this worker; atexit must neither destroy nor join it.
inline c10::ThreadPool& graph_cleanup_thread() {
  static auto* pool = new c10::ThreadPool(1);
  return *pool;
}

inline bool in_capture(cudaStream_t stream, c10::CaptureId_t capture) {
  // The legacy stream cannot join a capture. Torch's process-wide maps may
  // also contain entries for external streams their callers have destroyed.
  if (!stream || stream == cudaStreamLegacy) {
    return false;
  }
  cudaStreamCaptureStatus status;
  c10::CaptureId_t id;
  auto result = cudaStreamGetCaptureInfo(stream, &status, &id);
  if (result == cudaErrorInvalidResourceHandle || result == cudaErrorInvalidValue) {
    (void)cudaGetLastError();
    return false;
  }
  C10_CUDA_CHECK(result);
  return status == cudaStreamCaptureStatusActive && id == capture;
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

  CachedWorkspaces cached_workspaces() const {
    // An opaque GEMM with prewarmed scratch can bypass both dispatch and the
    // allocator. Hold existing entries only for the body, even if a client
    // clears the cache before we can discover which streams joined it.
    CachedWorkspaces cached;
    for (auto* cache : workspace_caches()) {
      std::unique_lock lock(cache->mutex);
      for (auto& [key, workspace] : cache->map) {
        auto stream = static_cast<cudaStream_t>(std::get<1>(key));
        if (!stream || stream == cudaStreamLegacy ||
            workspace.first.device() != c10::Device(c10::kCUDA, *device_)) {
          continue;
        }
        auto owner = BlasWorkspace::share(workspace.first);
        if (!allocations_.count(owner)) {
          cached.emplace_back(stream, std::move(owner));
        }
      }
    }
    return cached;
  }

  void collect_workspaces(cudaStream_t child, c10::CaptureId_t capture,
                          const StreamWorkspaces& streams, const CachedWorkspaces& cached) {
    auto joined = [&](cudaStream_t stream) {
      return stream == child || streams.count(stream) || in_capture(stream, capture);
    };
    for (auto* cache : workspace_caches()) {
      std::unique_lock lock(cache->mutex);
      for (auto it = cache->map.begin(); it != cache->map.end();) {
        auto stream = static_cast<cudaStream_t>(std::get<1>(it->first));
        auto& entry = it->second.first;
        // An opaque C++ operator can join its own stream without dispatching
        // a BLAS op through Python. Its cache entry is visible until child end.
        if (entry.device() != c10::Device(c10::kCUDA, *device_) || !joined(stream)) {
          ++it;
          continue;
        }
        allocations_.insert(BlasWorkspace::share(entry));
        // Torch destroys the native child stream at end-of-node. The worker
        // and user side streams stay live and keep their shared cache owner.
        if (stream == child) {
          it = cache->map.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (const auto& [stream, owner] : cached) {
      if (!owner->cached && joined(stream)) {
        allocations_.insert(owner);
      }
    }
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

  std::optional<c10::DeviceIndex> device_;
  cudaStream_t stream_ = nullptr;
  std::optional<unsigned long long> last_capture_id_;
  BlasWorkspace::Retained allocations_;
};

// The native allocator consults the capture filter before returning a block,
// including when an opaque C++ operator bypasses the Python dispatcher. Once
// a cache entry is gone, prepare its replacement before the next BLAS call.
class WorkspaceScope {
 public:
  explicit WorkspaceScope(std::shared_ptr<ConditionalWorker> worker)
      : worker_(std::move(worker)), child_(c10::cuda::getCurrentCUDAStream()),
        capture_(c10::cuda::currentStreamCaptureIdMayInitCtx().value()),
        native_(c10::cuda::CUDACachingAllocator::get()->name() == "native"),
        cached_(worker_->cached_workspaces()), parent_(std::exchange(active_, this)) {}

  void enter_op(bool may_use_blas) {
    if (active_ != this) {
      return;
    }
    if (may_use_blas) {
      auto stream = c10::cuda::getCurrentCUDAStream().stream();
      auto it = streams_.find(stream);
      if (it == streams_.end() && stream != child_ && !in_capture(stream, capture_)) {
        return;
      }
      if (it == streams_.end() || !it->second.ready()) {
        auto previous = std::exchange(active_, nullptr);
        auto resume = c10::make_scope_exit([previous] { active_ = previous; });
        streams_.insert_or_assign(stream, worker_->prepare_workspaces());
      }
    }
    guard_allocations_ = may_use_blas;
  }

  static void check_allocation(cudaStream_t stream) {
    if (active_ && active_->guard_allocations_) {
      auto it = active_->streams_.find(stream);
      if (it != active_->streams_.end()) {
        it->second.check();
      }
    }
  }

  void leave_op(bool success) {
    // Keep the guard armed between dispatches, including for direct C++ calls.
    bool guarded = std::exchange(guard_allocations_, true);
    if (active_ == this && success && guarded && !native_) {
      // cudaMallocAsync has no routing filter to check inside opaque ATen calls.
      check_allocation(c10::cuda::getCurrentCUDAStream());
    }
  }

  void close() {
    if (active_ == this) {
      active_ = parent_;
      worker_->collect_workspaces(child_, capture_, streams_, cached_);
    }
  }

  ~WorkspaceScope() {
    if (active_ == this) {
      active_ = parent_;
    }
  }

 private:
  std::shared_ptr<ConditionalWorker> worker_;
  cudaStream_t child_;
  c10::CaptureId_t capture_;
  bool native_;
  bool guard_allocations_ = true;
  StreamWorkspaces streams_;
  CachedWorkspaces cached_;
  WorkspaceScope* parent_;
  inline static thread_local WorkspaceScope* active_ = nullptr;
};

}  // namespace pllm

inline void bind_conditional_worker(pybind11::module_& module) {
  using pllm::ConditionalWorker;
  pybind11::class_<pllm::WorkspaceScope>(module, "WorkspaceScope")
      .def("enter_op", &pllm::WorkspaceScope::enter_op)
      .def("leave_op", &pllm::WorkspaceScope::leave_op)
      .def("close", &pllm::WorkspaceScope::close);
  pybind11::class_<ConditionalWorker, std::shared_ptr<ConditionalWorker>>(module, "Worker")
      .def(pybind11::init<>())
      .def("stream", &ConditionalWorker::stream)
      .def("retain_graph", &ConditionalWorker::retain_graph)
      .def("workspaces", [](std::shared_ptr<ConditionalWorker> worker) {
        return std::make_unique<pllm::WorkspaceScope>(std::move(worker));
      });
}
