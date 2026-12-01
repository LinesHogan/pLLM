// Own the stream and library scratch used by a CUDA graph's conditional bodies.
#pragma once

#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/record_function.h>
#include <c10/core/thread_pool.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/ScopeExit.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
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
                       Retained& retained, c10::Allocator& allocator, bool fresh = false) {
    std::unique_lock lock(cache.mutex);
    auto it = cache.map.find(key);
    if (fresh || it == cache.map.end() || it->second.second < bytes) {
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

// CUDA can invoke release after static destructors have started. The process
// reclaims this worker; atexit must neither destroy nor join it.
inline c10::ThreadPool& graph_cleanup_thread() {
  static auto* pool = new c10::ThreadPool(1);
  return *pool;
}

inline bool in_capture(cudaStream_t stream, c10::CaptureId_t capture, bool include_invalidated = false) {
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
  if (include_invalidated && result == cudaErrorStreamCaptureInvalidated) {
    (void)cudaGetLastError();
    return true;
  }
  C10_CUDA_CHECK(result);
  return (include_invalidated && status == cudaStreamCaptureStatusInvalidated) ||
         (status == cudaStreamCaptureStatusActive && id == capture);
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
  friend class WorkspaceScope;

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

// Torch reserves handles per thread. Hide this handle's warm non-exclusive
// entries even from raw C++ lookups that do not go through a dispatcher.
// Keeping the saved nodes under a scope-private handle lets Torch clear them
// normally (including clear-for-stream), without a second cache or a clear hook.
class ScopedWorkspaceCache {
 public:
  ScopedWorkspaceCache(at::cuda::WorkspaceMapWithMutex& cache, c10::Device device,
                       cudaStream_t exclusive, std::function<void*()> reserve, bool watch_clear = false)
      : cache_(cache), device_(device), exclusive_(exclusive), reserve_(std::move(reserve)) {
    // Copy-only bodies on a cold thread do not need a cuBLAS handle.
    if (has_workspace()) {
      handle_ = reserve_();
    }
    std::unique_lock lock(cache_.mutex);
    if (watch_clear) {
      // cudaMallocAsync has no capture filter. A missing marker at exit means
      // a raw workspace could have been created and cleared between dispatches.
      cache_.map.try_emplace({this, nullptr});
    }
    if (handle_) {
      move_entries(handle_, this);
    }
  }

  ScopedWorkspaceCache(const ScopedWorkspaceCache&) = delete;

  BlasWorkspace::Owner install(cudaStream_t stream, size_t bytes, BlasWorkspace::Retained& retained,
                               c10::Allocator& allocator) {
    if (!handle_) {
      handle_ = reserve_();
    }
    if (stream != exclusive_ && temporary_.insert(stream).second) {
      // All eager entries were saved at scope entry. A later raw lookup
      // has unknown ownership and may already have recorded this address.
      std::unique_lock lock(cache_.mutex);
      TORCH_CHECK(cache_.map.count({handle_, stream}) == 0,
                  "Join the side stream before using it for BLAS inside the conditional body");
    }
    return BlasWorkspace::install(cache_, {handle_, stream}, bytes, retained, allocator, stream != exclusive_);
  }

  // A cudaMallocAsync miss on a joined stream records a graph-owned allocation
  // node. CUDA disallows these in conditional bodies, but Torch may already
  // have cached the address before CUDA reports the error.
  bool check_async(c10::CaptureId_t capture) {
    if (!handle_ && has_workspace()) {
      handle_ = reserve_();
    }
    std::unique_lock lock(cache_.mutex);
    bool intact = cache_.map.count({this, nullptr}) != 0;
    for (auto it = cache_.map.lower_bound({handle_, nullptr});
         it != cache_.map.end() && std::get<0>(it->first) == handle_;) {
      auto entry = it++;
      auto stream = static_cast<cudaStream_t>(std::get<1>(entry->first));
      if (in_capture(stream, capture, true) && entry->second.first.get_deleter() != BlasWorkspace::drop) {
        cache_.map.erase(entry);
        intact = false;
      }
    }
    return intact;
  }

  ~ScopedWorkspaceCache() {
    std::unique_lock lock(cache_.mutex);
    cache_.map.erase({this, nullptr});
    for (auto stream : temporary_) {
      cache_.map.erase({handle_, stream});
    }
    if (handle_) {
      move_entries(this, handle_);
    }
  }

 private:
  bool has_workspace() const {
    std::shared_lock lock(cache_.mutex);
    return std::any_of(cache_.map.begin(), cache_.map.end(), [&](const auto& entry) {
      auto stream = static_cast<cudaStream_t>(std::get<1>(entry.first));
      return stream && stream != cudaStreamLegacy && entry.second.first.device() == device_;
    });
  }

  // Re-keying map nodes preserves the DataPtr, size and deleter without allocating.
  void move_entries(void* from, void* to) {
    for (auto it = cache_.map.lower_bound({from, nullptr});
         it != cache_.map.end() && std::get<0>(it->first) == from;) {
      auto entry = it++;
      auto stream = static_cast<cudaStream_t>(std::get<1>(entry->first));
      if (stream && stream != cudaStreamLegacy && stream != exclusive_) {
        auto node = cache_.map.extract(entry);
        std::get<0>(node.key()) = to;
        cache_.map.insert(std::move(node));
      }
    }
  }

  at::cuda::WorkspaceMapWithMutex& cache_;
  c10::Device device_;
  cudaStream_t exclusive_;
  std::function<void*()> reserve_;
  void* handle_ = nullptr;
  std::unordered_set<cudaStream_t> temporary_;
};

class WorkspaceScope {
 public:
  explicit WorkspaceScope(std::shared_ptr<ConditionalWorker> worker)
      : worker_(std::move(worker)), child_(c10::cuda::getCurrentCUDAStream()),
        capture_(c10::cuda::currentStreamCaptureIdMayInitCtx().value()),
        native_(c10::cuda::CUDACachingAllocator::get()->name() == "native") {
    auto device = c10::Device(c10::kCUDA, *worker_->device_);
    blas_.emplace(at::cuda::cublas_handle_stream_to_workspace(), device, worker_->stream_, [] {
      c10::cuda::CUDAStreamCaptureModeGuard guard(cudaStreamCaptureModeRelaxed);
      return at::cuda::getCurrentCUDABlasHandle(false);
    }, !native_);
    lt_.emplace(at::cuda::cublaslt_handle_stream_to_workspace(), device, worker_->stream_, [] {
      c10::cuda::CUDAStreamCaptureModeGuard guard(cudaStreamCaptureModeRelaxed);
      return at::cuda::getCurrentCUDABlasLtHandle();
    }, !native_);
    if (!active_) {
      callback_ = at::addThreadLocalCallback(
          at::RecordFunctionCallback(before_gemm).scopes({at::RecordScope::FUNCTION}));
    }
    parent_ = std::exchange(active_, this);
  }

  void enter_op(bool may_use_blas) {
    if (active_ == this) {
      if (may_use_blas) {
        prepare_current_stream();
      }
      guard_allocations_ = may_use_blas;
    }
  }

  static void observe_allocation(cudaStream_t stream, c10::CaptureId_t capture, bool joined) {
    if (active_ && active_->capture_ == capture && active_->guard_allocations_) {
      if (!joined) {
        // A raw lookup here could warm the handle and later bypass this filter
        // if the same stream joins the graph inside an opaque operator.
        active_->eager_streams_.insert(stream);
        return;
      }
      auto it = active_->streams_.find(stream);
      TORCH_CHECK(it != active_->streams_.end(),
                  "Prepare the joined stream with a dispatched BLAS operation before using raw cuBLAS");
      it->second.check();
    }
  }

  void leave_op(bool success) {
    // Keep the guard armed between dispatches, including for direct C++ calls.
    bool guarded = std::exchange(guard_allocations_, true);
    if (active_ == this && success && guarded && !native_ &&
        in_capture(c10::cuda::getCurrentCUDAStream(), capture_)) {
      observe_allocation(c10::cuda::getCurrentCUDAStream(), capture_, true);
    }
  }

  void close() {
    if (active_ == this) {
      auto restore = c10::make_scope_exit([this] { detach(); });
      if (!native_) {
        bool blas_ok = blas_->check_async(capture_);
        bool lt_ok = lt_->check_async(capture_);
        TORCH_CHECK(blas_ok && lt_ok, "BLAS workspace cache changed inside a captured operator; retry graph capture");
      }
      for (auto stream : eager_streams_) {
        TORCH_CHECK(!in_capture(stream, capture_),
                    "Join the side stream before using it for BLAS inside the conditional body");
      }
      if (preparation_error_) {
        std::rethrow_exception(preparation_error_);
      }
    }
  }

  ~WorkspaceScope() {
    if (active_ == this) {
      detach();
    }
  }

 private:
  void detach() {
    active_ = parent_;
    if (callback_ != at::INVALID_CALLBACK_HANDLE) {
      at::removeCallback(callback_);
    }
    lt_.reset();
    blas_.reset();
  }

  // An opaque operator may dispatch ATen GEMM in C++ after switching streams.
  // This boundary precedes both the handle lookup and the allocator filter.
  static std::unique_ptr<at::ObserverContext> before_gemm(const at::RecordFunction& op) {
    if (active_) {
      std::string_view name(op.name());
      if (name == "aten::mm" || name == "aten::bmm" || name == "aten::addmm" || name == "aten::baddbmm") {
        // RecordFunction logs callback exceptions. Surface a preparation failure
        // to the capture owner even when the native operator handles its error.
        try {
          active_->prepare_current_stream();
        } catch (...) {
          active_->preparation_error_ = std::current_exception();
        }
      }
    }
    return nullptr;
  }

  void prepare_current_stream() {
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto it = streams_.find(stream);
    if (it == streams_.end() && stream != child_ && !in_capture(stream, capture_)) {
      eager_streams_.insert(stream);
      return;
    }
    if (it == streams_.end() || !it->second.ready()) {
      auto previous = std::exchange(active_, nullptr);
      auto resume = c10::make_scope_exit([previous] { active_ = previous; });
      auto& allocator = *c10::cuda::CUDACachingAllocator::get();
      auto bytes = at::cuda::getChosenWorkspaceSize();
      auto lt_bytes = at::cuda::getCUDABlasLtWorkspaceSize();
      auto blas = blas_->install(stream, bytes, worker_->allocations_, allocator);
      auto lt = lt_->install(stream, lt_bytes, worker_->allocations_, allocator);
      streams_.insert_or_assign(stream, WorkspaceUse{blas, lt, bytes, lt_bytes});
    }
  }

  std::shared_ptr<ConditionalWorker> worker_;
  cudaStream_t child_;
  c10::CaptureId_t capture_;
  bool native_;
  bool guard_allocations_ = true;
  std::unordered_map<cudaStream_t, WorkspaceUse> streams_;
  std::unordered_set<cudaStream_t> eager_streams_;
  std::optional<ScopedWorkspaceCache> blas_, lt_;
  at::CallbackHandle callback_ = at::INVALID_CALLBACK_HANDLE;
  std::exception_ptr preparation_error_;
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
