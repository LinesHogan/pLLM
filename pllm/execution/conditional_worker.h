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
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string_view>
#include <thread>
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
                       Retained& retained, c10::Allocator& allocator) {
    std::unique_lock lock(cache.mutex);
    auto it = cache.map.find(key);
    // A raw lookup since scope entry could already have recorded this address.
    // Only a workspace already retained by this graph may be reused or resized.
    TORCH_CHECK(it == cache.map.end() ||
                    (it->second.first.get_deleter() == drop &&
                     retained.count(*static_cast<Owner*>(it->second.first.get_context()))),
                "BLAS workspace cache changed inside a captured operator; retry graph capture");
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
  void *handle, *lt_handle;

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

inline std::optional<c10::CaptureId_t> stream_capture(
    cudaStream_t stream, std::optional<c10::CaptureId_t> invalidated = std::nullopt) {
  // The legacy stream cannot join a capture. Torch's process-wide maps may
  // also contain entries for external streams their callers have destroyed.
  if (!stream || stream == cudaStreamLegacy) {
    return std::nullopt;
  }
  cudaStreamCaptureStatus status;
  c10::CaptureId_t id;
  auto result = cudaStreamGetCaptureInfo(stream, &status, &id);
  if (result == cudaErrorInvalidResourceHandle || result == cudaErrorInvalidValue) {
    (void)cudaGetLastError();
    return std::nullopt;
  }
  if (result == cudaErrorStreamCaptureInvalidated) {
    (void)cudaGetLastError();
    return invalidated;
  }
  C10_CUDA_CHECK(result);
  if (status == cudaStreamCaptureStatusInvalidated) {
    return invalidated;
  }
  return status == cudaStreamCaptureStatusActive ? std::optional(id) : std::nullopt;
}

inline bool in_capture(cudaStream_t stream, c10::CaptureId_t capture, bool include_invalidated = false) {
  return stream_capture(stream, include_invalidated ? std::optional(capture) : std::nullopt) == capture;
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
  std::mutex workspace_mutex_;
  BlasWorkspace::Retained allocations_;
};

// A stream may join inside a raw C++ call, before either dispatch or an
// allocation. Hide warm eager entries from every handle before that can happen.
// Saved nodes stay in Torch's map, so both clear operations still release them.
class ScopedWorkspaceCache {
 public:
  using Key = BlasWorkspace::Key;
  ScopedWorkspaceCache(at::cuda::WorkspaceMapWithMutex& cache, c10::Device device,
                       cudaStream_t exclusive, std::atomic<bool>& cleared, c10::CaptureId_t capture = 0)
      : cache_(cache), device_(device), exclusive_(exclusive),
        parked_(&cache == &at::cuda::cublas_handle_stream_to_workspace() ? blas_keys_ : lt_keys_) {
    std::unique_lock lock(cache_.mutex);
    ++parked_.scopes;
    try {
      cache_.map.try_emplace({this, nullptr}, c10::DataPtr(nullptr, &cleared, mark_clear, device), 0);
      for (auto it = cache_.map.begin(); it != cache_.map.end();) {
        auto entry = it++;
        auto stream = static_cast<cudaStream_t>(std::get<1>(entry->first));
        if (!stream || stream == cudaStreamLegacy || stream == exclusive_ ||
            entry->second.first.device() != device_ || parked_.is_shadow(entry->first)) {
          continue;
        }
        if (device_.is_cuda()) {
          if (auto id = stream_capture(stream); id && *id != capture) {
            continue;
          }
        }
        auto& token = parked_.keys[entry->first];
        Key shadow{&token, stream};
        if (!cache_.map.count(shadow)) {
          parked_.shadows.insert(&token);
          auto node = cache_.map.extract(entry);
          node.key() = shadow;
          cache_.map.insert(std::move(node));
        }
      }
    } catch (...) {
      restore();
      throw;
    }
  }

  ScopedWorkspaceCache(const ScopedWorkspaceCache&) = delete;

  BlasWorkspace::Owner install(void* handle, cudaStream_t stream, size_t bytes,
                               BlasWorkspace::Retained& retained, c10::Allocator& allocator) {
    Key key{handle, stream};
    if (stream != exclusive_) {
      temporary_.insert(key);
    }
    return BlasWorkspace::install(cache_, key, bytes, retained, allocator);
  }

  bool has_saved_entry(cudaStream_t stream) const {
    std::shared_lock lock(cache_.mutex);
    return std::any_of(parked_.keys.begin(), parked_.keys.end(), [&](auto& entry) {
      return std::get<1>(entry.first) == stream && cache_.map.count({&entry.second, stream});
    });
  }

  bool finish(c10::CaptureId_t capture, bool async) {
    std::unique_lock lock(cache_.mutex);
    bool intact = true;
    for (auto it = cache_.map.begin(); it != cache_.map.end();) {
      auto entry = it++;
      auto stream = static_cast<cudaStream_t>(std::get<1>(entry->first));
      if (entry->second.first.device() == device_ && !parked_.is_shadow(entry->first) &&
          entry->second.first.get_deleter() != BlasWorkspace::drop && in_capture(stream, capture, async)) {
        // cudaMallocAsync can insert an allocation before CUDA invalidates
        // the conditional capture. Neither allocator may leave it cached.
        cache_.map.erase(entry);
        intact = false;
      }
    }
    return intact;
  }

  ~ScopedWorkspaceCache() {
    std::unique_lock lock(cache_.mutex);
    for (auto key : temporary_) {
      cache_.map.erase(key);
    }
    restore();
  }

 private:
  // Both tables are accessed exclusively under the corresponding Torch map's
  // mutex. A nested or concurrent scope cannot restore an eager address early.
  struct Parked {
    size_t scopes;
    std::map<Key, char> keys;
    std::unordered_set<void*> shadows;
    bool is_shadow(const Key& key) const { return shadows.count(std::get<0>(key)); }
  };
  inline static Parked blas_keys_{}, lt_keys_{};

  static void mark_clear(void* ptr) { *static_cast<std::atomic<bool>*>(ptr) = true; }

  void restore() {
    if (auto marker = cache_.map.find({this, nullptr}); marker != cache_.map.end()) {
      marker->second.first.release_context();
      cache_.map.erase(marker);
    }
    if (--parked_.scopes == 0) {
      for (auto& [key, token] : parked_.keys) {
        auto node = cache_.map.extract({&token, std::get<1>(key)});
        if (node) {
          node.key() = key;
          // If eager work populated this key in the meantime, keep its newer entry.
          cache_.map.insert(std::move(node));
        }
      }
      parked_.keys.clear();
      parked_.shadows.clear();
    }
  }

  at::cuda::WorkspaceMapWithMutex& cache_;
  c10::Device device_;
  cudaStream_t exclusive_;
  Parked& parked_;
  std::set<Key> temporary_;
};

class WorkspaceScope {
 public:
  using Ptr = std::shared_ptr<WorkspaceScope>;
  using Lane = std::pair<cudaStream_t, std::thread::id>;

  explicit WorkspaceScope(std::shared_ptr<ConditionalWorker> worker)
      : worker_(std::move(worker)), capture_(c10::cuda::currentStreamCaptureIdMayInitCtx().value()),
        native_(c10::cuda::CUDACachingAllocator::get()->name() == "native") {
    auto device = c10::Device(c10::kCUDA, *worker_->device_);
    blas_.emplace(at::cuda::cublas_handle_stream_to_workspace(), device, worker_->stream_, cache_cleared_, capture_);
    lt_.emplace(at::cuda::cublaslt_handle_stream_to_workspace(), device, worker_->stream_, cache_cleared_, capture_);
  }

  static Ptr open(std::shared_ptr<ConditionalWorker> worker) {
    auto scope = std::make_shared<WorkspaceScope>(std::move(worker));
    std::lock_guard lock(registry_mutex_);
    TORCH_INTERNAL_ASSERT(registry_.emplace(scope->capture_, scope).second);
    scope->registered_ = true;
    ++active_scopes_;
    return scope;
  }

  ~WorkspaceScope() { unregister(); }

  static void register_callback() {
    at::addGlobalCallback(at::RecordFunctionCallback(before_op, [](const at::RecordFunction&, at::ObserverContext*) {})
                              .scopes({at::RecordScope::FUNCTION}));
  }

  void enter_op(bool may_use_blas) {
    if (may_use_blas && in_capture(c10::cuda::getCurrentCUDAStream(), capture_)) {
      prepare_current_stream();
    }
    unchecked_ = may_use_blas ? nullptr : this;
  }

  static void check_allocation(c10::CaptureId_t capture, cudaStream_t stream, bool joined) {
    if (auto scope = find(capture); scope && unchecked_ != scope.get()) {
      std::lock_guard lock(scope->observations_);
      if (!joined) {
        // A later raw hit on this stream could bypass the filter after it joins.
        scope->eager_streams_.insert(stream);
        return;
      }
      Lane lane{stream, std::this_thread::get_id()};
      auto it = scope->streams_.find(lane);
      if (it == scope->streams_.end()) {
        // A factory's allocation cannot have cached a raw workspace, even
        // when a cache clear happened earlier in this same conditional body.
        scope->unprepared_streams_[lane] |= factory_ != scope.get();
      } else {
        it->second.check();
      }
    }
  }

  void leave_op(bool success) {
    bool guarded = std::exchange(unchecked_, nullptr) != this;
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    if (success && guarded && !native_ && in_capture(stream, capture_)) {
      check_allocation(capture_, stream, true);
    }
  }

  void close() {
    if (!unregister()) {
      return;
    }
    std::lock_guard op(worker_->workspace_mutex_);
    auto restore = c10::make_scope_exit([this] {
      lt_.reset();
      blas_.reset();
    });
    bool blas_ok = blas_->finish(capture_, !native_);
    bool lt_ok = lt_->finish(capture_, !native_);
    std::unique_lock lock(observations_);
    if (preparation_error_) {
      std::rethrow_exception(preparation_error_);
    }
    auto pending = std::move(unprepared_streams_);
    auto eager = std::move(eager_streams_);
    lock.unlock();
    for (auto& [lane, raw] : pending) {
      if (raw) {
        check_raw_stream(lane.first);
      }
    }
    for (auto stream : eager) {
      if (in_capture(stream, capture_)) {
        check_raw_stream(stream);
      }
    }
    TORCH_CHECK(blas_ok && lt_ok && !(cache_cleared_ && !native_),
                "BLAS workspace cache changed inside a captured operator; retry graph capture");
  }

 private:
  void check_raw_stream(cudaStream_t stream) const {
    // A raw allocation has no dispatcher boundary. A surviving saved entry
    // proves that neither a global nor a stream-specific clear hid its lookup.
    TORCH_CHECK(!cache_cleared_ && (blas_->has_saved_entry(stream) || lt_->has_saved_entry(stream)),
                "BLAS workspace cache changed inside a captured operator; retry graph capture");
  }

  bool unregister() {
    std::lock_guard lock(registry_mutex_);
    if (!std::exchange(registered_, false)) {
      return false;
    }
    registry_.erase(capture_);
    --active_scopes_;
    return true;
  }

  struct FactoryAllocation : at::ObserverContext {
    explicit FactoryAllocation(WorkspaceScope* scope) : previous(std::exchange(factory_, scope)) {}
    ~FactoryAllocation() override { factory_ = previous; }
    WorkspaceScope* previous;
  };

  static Ptr find(c10::CaptureId_t capture) {
    std::lock_guard lock(registry_mutex_);
    auto it = registry_.find(capture);
    return it == registry_.end() ? nullptr : it->second.lock();
  }

  // Dispatcher modes belong to the calling thread. RecordFunction also sees
  // nested ATen GEMMs submitted by an opaque operator's other host threads.
  static std::unique_ptr<at::ObserverContext> before_op(const at::RecordFunction& op) {
    if (!active_scopes_.load(std::memory_order_relaxed)) {
      return nullptr;
    }
    auto name = std::string_view(op.name());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto id = stream_capture(stream);
    if (auto scope = id ? find(*id) : nullptr; scope && unchecked_ != scope.get()) {
      if (name.substr(0, 11) == "aten::empty" || name.substr(0, 15) == "aten::new_empty") {
        return std::make_unique<FactoryAllocation>(scope.get());
      }
      // Python classifies operators on its body stream. An opaque C++ op can
      // dispatch arbitrary BLAS-backed operators after switching thread/stream.
      bool internal = std::this_thread::get_id() != scope->thread_ ||
                      (stream != scope->child_ && stream != scope->worker_->stream_);
      if (internal || name == "aten::mm" || name == "aten::bmm" || name == "aten::addmm" || name == "aten::baddbmm") {
        try {
          scope->prepare_current_stream();
        } catch (...) {
          std::lock_guard lock(scope->observations_);
          scope->preparation_error_ = std::current_exception();
        }
      }
    }
    return nullptr;
  }

  void prepare_current_stream() {
    std::lock_guard op(worker_->workspace_mutex_);
    if (!blas_) {
      return;
    }
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    Lane lane{stream, std::this_thread::get_id()};
    auto previous = std::exchange(unchecked_, this);
    auto resume = c10::make_scope_exit([previous] { unchecked_ = previous; });
    c10::cuda::CUDAStreamCaptureModeGuard guard(cudaStreamCaptureModeRelaxed);
    auto handle = at::cuda::getCurrentCUDABlasHandle(false);
    auto lt_handle = at::cuda::getCurrentCUDABlasLtHandle();
    {
      std::unique_lock lock(observations_);
      auto it = streams_.find(lane);
      if (it != streams_.end() && it->second.ready() && it->second.handle == handle && it->second.lt_handle == lt_handle) {
        return;
      }
      auto pending = unprepared_streams_.find(lane);
      bool raw = pending != unprepared_streams_.end() && pending->second;
      lock.unlock();
      if (raw) {
        check_raw_stream(stream);
      }
    }
    auto& allocator = *c10::cuda::CUDACachingAllocator::get();
    auto bytes = at::cuda::getChosenWorkspaceSize();
    auto lt_bytes = at::cuda::getCUDABlasLtWorkspaceSize();
    auto blas = blas_->install(handle, stream, bytes, worker_->allocations_, allocator);
    auto lt = lt_->install(lt_handle, stream, lt_bytes, worker_->allocations_, allocator);
    std::lock_guard lock(observations_);
    streams_.insert_or_assign(lane, WorkspaceUse{blas, lt, bytes, lt_bytes, handle, lt_handle});
    unprepared_streams_.erase(lane);
  }

  std::shared_ptr<ConditionalWorker> worker_;
  c10::CaptureId_t capture_;
  cudaStream_t child_ = c10::cuda::getCurrentCUDAStream().stream();
  std::thread::id thread_ = std::this_thread::get_id();
  bool native_;
  std::atomic<bool> cache_cleared_{false};
  std::optional<ScopedWorkspaceCache> blas_, lt_;
  std::mutex observations_;
  bool registered_ = false;
  std::unordered_set<cudaStream_t> eager_streams_;
  std::map<Lane, WorkspaceUse> streams_;
  std::map<Lane, bool> unprepared_streams_;
  std::exception_ptr preparation_error_;
  inline static thread_local WorkspaceScope* factory_ = nullptr;
  inline static thread_local WorkspaceScope* unchecked_ = nullptr;
  inline static std::mutex registry_mutex_;
  inline static std::unordered_map<c10::CaptureId_t, std::weak_ptr<WorkspaceScope>> registry_;
  inline static std::atomic<unsigned> active_scopes_{0};
};

}  // namespace pllm

inline void bind_conditional_worker(pybind11::module_& module) {
  using pllm::ConditionalWorker;
  pllm::WorkspaceScope::register_callback();
  pybind11::class_<pllm::WorkspaceScope, pllm::WorkspaceScope::Ptr>(module, "WorkspaceScope")
      .def("enter_op", &pllm::WorkspaceScope::enter_op)
      .def("leave_op", &pllm::WorkspaceScope::leave_op)
      .def("close", &pllm::WorkspaceScope::close);
  pybind11::class_<ConditionalWorker, std::shared_ptr<ConditionalWorker>>(module, "Worker")
      .def(pybind11::init<>())
      .def("stream", &ConditionalWorker::stream)
      .def("retain_graph", &ConditionalWorker::retain_graph)
      .def("workspaces", &pllm::WorkspaceScope::open);
}
