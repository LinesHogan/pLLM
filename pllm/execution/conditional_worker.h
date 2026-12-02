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

#include <algorithm>
#include <atomic>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace pllm {

using PoolSegments = std::vector<c10::cuda::CUDACachingAllocator::SegmentInfo>;

inline bool workspace_in_pool(const c10::DataPtr& data, c10::MempoolId_t pool, const PoolSegments& segments) {
  auto ptr = reinterpret_cast<uintptr_t>(data.get());
  return std::any_of(segments.begin(), segments.end(), [&](const auto& segment) {
    return segment.owner_private_pool_id == pool && segment.device == data.device().index() &&
        ptr >= segment.address && ptr - segment.address < segment.total_size;
  });
}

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
                       Retained& retained, c10::Allocator& allocator,
                       std::optional<c10::MempoolId_t> pool = std::nullopt) {
    std::unique_lock lock(cache.mutex);
    auto lookup = [&] {
      auto it = cache.map.find(key);
      // A raw lookup may have recorded this address, including while the
      // mutex was released to allocate. Only resize entries owned by this graph.
      TORCH_CHECK(it == cache.map.end() ||
                      (it->second.first.get_deleter() == drop &&
                       retained.count(*static_cast<Owner*>(it->second.first.get_context()))),
                  "BLAS workspace cache changed inside a captured operator; retry graph capture");
      return it;
    };
    auto it = lookup();
    if (it == cache.map.end() || it->second.second < bytes) {
      lock.unlock();
      auto allocation = allocator.allocate(bytes);
      if (pool && allocation.get()) {
        auto segments = c10::cuda::CUDACachingAllocator::snapshot(*pool, false).segments;
        TORCH_CHECK(workspace_in_pool(allocation, *pool, segments),
                    "Captured BLAS workspace was allocated outside the conditional graph pool; "
                    "run the GEMM outside torch.cuda.use_mem_pool(other_pool)");
      }
      lock.lock();
      it = lookup();
      if (it == cache.map.end() || it->second.second < bytes) {
        it = cache.map.insert_or_assign(key, std::make_pair(std::move(allocation), bytes)).first;
      }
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

inline bool is_per_thread_or_default_stream(cudaStream_t stream) {
  return stream == nullptr || stream == cudaStreamLegacy || stream == cudaStreamPerThread;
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
                       cudaStream_t exclusive, std::atomic<bool>& cleared, c10::CaptureId_t capture = 0,
                       bool nested = false)
      : cache_(cache), device_(device), exclusive_(exclusive),
        parked_(&cache == &at::cuda::cublas_handle_stream_to_workspace() ? blas_keys_ : lt_keys_) {
    std::unique_lock lock(cache_.mutex);
    ++parked_.scopes;
    try {
      // A per-thread default stream can hit a foreign eager allocation even
      // when the allocator supplies no callbacks (cudaMallocAsync).
      for (cudaStream_t stream : {cudaStream_t{}, cudaStreamLegacy, cudaStreamPerThread}) {
        cache_.map.try_emplace({this, stream}, c10::DataPtr(nullptr, &cleared, mark_clear, device), 0);
      }
      for (auto it = cache_.map.begin(); it != cache_.map.end();) {
        auto entry = it++;
        auto stream = static_cast<cudaStream_t>(std::get<1>(entry->first));
        if (is_exclusive(stream) ||
            entry->second.first.device() != device_ || is_marker(entry->second.first) || parked_.is_shadow(entry->first)) {
          continue;
        }
        if (device_.is_cuda() && !is_per_thread_or_default_stream(stream)) {
          if (auto id = stream_capture(stream); id && *id != capture) {
            continue;
          }
        }
        // A nested body must return a newly parked default workspace to its
        // enclosing scope for collection before eager entries are restored.
        auto& keys = nested && is_per_thread_or_default_stream(stream) ? parent_keys_ : parked_.keys;
        auto& token = keys[entry->first];
        Key shadow{&token, stream};
        if (auto saved = cache_.map.find(shadow); saved != cache_.map.end()) {
          saved->second = std::move(entry->second);
          cache_.map.erase(entry);
        } else {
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
                               BlasWorkspace::Retained& retained, c10::Allocator& allocator,
                               std::optional<c10::MempoolId_t> pool = std::nullopt) {
    Key key{handle, stream};
    auto owner = BlasWorkspace::install(cache_, key, bytes, retained, allocator, pool);
    touched_default_ |= is_per_thread_or_default_stream(stream);
    if (!is_exclusive(stream)) {
      temporary_.insert_or_assign(key, owner);
    }
    return owner;
  }

  // Torch allocates on a BLAS cache miss outside its map mutex. The filter
  // holds an allocator lock, so it must never wait for a concurrent cache clear.
  bool watch(cudaStream_t stream) {
    std::unique_lock lock(cache_.mutex, std::try_to_lock);
    if (!lock) {
      return false;
    }
    cache_.map.try_emplace({this, stream}, c10::DataPtr(nullptr, nullptr, mark_clear, device_), 0);
    return true;
  }

  bool watched(cudaStream_t stream) {
    std::shared_lock lock(cache_.mutex);
    return cache_.map.count({this, stream});
  }

  bool touched_default() const { return touched_default_; }
  bool concurrent_default() const { return concurrent_default_; }

  bool collect(c10::CaptureId_t capture, bool async, BlasWorkspace::Retained& retained,
               c10::MempoolId_t pool, std::optional<PoolSegments>& segments) {
    std::unique_lock lock(cache_.mutex);
    bool intact = true;
    for (auto it = cache_.map.begin(); it != cache_.map.end();) {
      auto entry = it++;
      auto stream = static_cast<cudaStream_t>(std::get<1>(entry->first));
      auto& data = entry->second.first;
      const bool default_stream = is_per_thread_or_default_stream(stream);
      if (data.device() != device_ || is_marker(data) || parked_.is_shadow(entry->first) ||
          !(default_stream || in_capture(stream, capture, async))) {
        continue;
      }
      // A foreign handle misses the eager entry parked at scope entry. Take
      // ownership of the actual workspace it allocated, including on side streams.
      touched_default_ |= default_stream;
      if (data.get_deleter() == BlasWorkspace::drop) {
        if (!retained.count(*static_cast<BlasWorkspace::Owner*>(data.get_context()))) {
          intact = false;  // Another graph owns this stream's scratch.
          continue;
        }
      } else {
        if (async && !default_stream) {
          // cudaMallocAsync may have published a pointer before CUDA reported
          // that allocation nodes are illegal in a conditional body.
          cache_.map.erase(entry);
          intact = false;
          continue;
        }
        if (data.get()) {
          if (!async && !segments) {
            // The allocator filter can inspect these maps. Release the map lock
            // for the snapshot and restart the walk in case a cache entry changed.
            lock.unlock();
            segments = c10::cuda::CUDACachingAllocator::snapshot(pool, false).segments;
            lock.lock();
            it = cache_.map.begin();
            continue;
          }
          if (!segments || !workspace_in_pool(data, pool, *segments)) {
            // A per-thread token cannot distinguish unrelated eager work from
            // a thread that warmed this address and then joined capture on a hit.
            concurrent_default_ |= default_stream;
            intact = false;
            continue;  // Leave the eager cache and its allocation intact.
          }
        }
        retained.insert(BlasWorkspace::share(data));
      }
      if (!is_exclusive(stream)) {
        cache_.map.erase(entry);
      }
    }
    return intact;
  }

  ~ScopedWorkspaceCache() {
    std::unique_lock lock(cache_.mutex);
    for (auto& [key, owner] : temporary_) {
      auto it = cache_.map.find(key);
      if (it != cache_.map.end() && it->second.first.get_deleter() == BlasWorkspace::drop &&
          *static_cast<BlasWorkspace::Owner*>(it->second.first.get_context()) == owner) {
        cache_.map.erase(it);
      }
    }
    restore();
  }

 private:
  bool is_exclusive(cudaStream_t stream) const { return exclusive_ && stream == exclusive_; }

  // Both tables are accessed exclusively under the corresponding Torch map's
  // mutex. A nested or concurrent scope cannot restore an eager address early.
  struct Parked {
    size_t scopes;
    std::map<Key, char> keys;
    std::unordered_set<void*> shadows;
    bool is_shadow(const Key& key) const { return shadows.count(std::get<0>(key)); }
  };
  inline static Parked blas_keys_{}, lt_keys_{};

  static bool is_marker(const c10::DataPtr& data) { return data.get_deleter() == mark_clear; }
  static void mark_clear(void* ptr) {
    if (ptr) {
      *static_cast<std::atomic<bool>*>(ptr) = true;
    }
  }

  void restore_keys(std::map<Key, char>& keys) {
    for (auto& [key, token] : keys) {
      auto node = cache_.map.extract({&token, std::get<1>(key)});
      if (node) {
        node.key() = key;
        // If eager work populated this key in the meantime, keep its newer entry.
        cache_.map.insert(std::move(node));
      }
      parked_.shadows.erase(&token);
    }
    keys.clear();
  }

  void restore() {
    auto it = cache_.map.lower_bound({this, nullptr});
    while (it != cache_.map.end() && std::get<0>(it->first) == this) {
      it->second.first.release_context();
      it = cache_.map.erase(it);
    }
    restore_keys(parent_keys_);
    if (--parked_.scopes == 0) {
      restore_keys(parked_.keys);
    }
  }

  at::cuda::WorkspaceMapWithMutex& cache_;
  c10::Device device_;
  cudaStream_t exclusive_;
  Parked& parked_;
  bool touched_default_ = false;
  bool concurrent_default_ = false;
  std::map<Key, char> parent_keys_;
  std::map<Key, BlasWorkspace::Owner> temporary_;
};

class WorkspaceScope {
 public:
  using Ptr = std::shared_ptr<WorkspaceScope>;

  WorkspaceScope(std::shared_ptr<ConditionalWorker> worker, c10::MempoolId_t pool)
      : worker_(std::move(worker)), capture_(c10::cuda::currentStreamCaptureIdMayInitCtx().value()),
        pool_(pool), native_(c10::cuda::CUDACachingAllocator::get()->name() == "native") {
    auto device = c10::Device(c10::kCUDA, *worker_->device_);
    const bool nested = observing_ && observing_->worker_ == worker_;
    blas_.emplace(at::cuda::cublas_handle_stream_to_workspace(), device, worker_->stream_,
                  cache_cleared_, capture_, nested);
    lt_.emplace(at::cuda::cublaslt_handle_stream_to_workspace(), device, worker_->stream_,
                cache_cleared_, capture_, nested);
  }

  static Ptr open(std::shared_ptr<ConditionalWorker> worker, c10::MempoolId_t pool) {
    auto scope = std::make_shared<WorkspaceScope>(std::move(worker), pool);
    if (!observing_) {
      scope->callback_ = at::addThreadLocalCallback(
          at::RecordFunctionCallback(before_op, [](const at::RecordFunction&, at::ObserverContext*) {})
              .scopes({at::RecordScope::FUNCTION}));
    }
    std::lock_guard lock(registry_mutex_);
    TORCH_INTERNAL_ASSERT(registry_.emplace(scope->capture_, scope.get()).second);
    scope->registered_ = true;
    scope->parent_ = std::exchange(observing_, scope.get());
    return scope;
  }

  ~WorkspaceScope() { unregister(); }

  void enter_op(bool may_use_blas) {
    if (may_use_blas && in_capture(c10::cuda::getCurrentCUDAStream(), capture_)) {
      prepare_current_stream();
    }
    unchecked_ = may_use_blas ? nullptr : this;
  }

  static void check_allocation(c10::CaptureId_t capture, cudaStream_t stream, bool joined) {
    std::lock_guard lock(registry_mutex_);
    auto it = registry_.find(capture);
    if (it == registry_.end()) {
      return;
    }
    auto& scope = *it->second;
    if (unchecked_ == &scope || factory_ == &scope) {
      return;
    }
    if (joined && observing_ == &scope) {
      auto prepared = scope.streams_.find(stream);
      if (prepared != scope.streams_.end()) {
        prepared->second.check();
        return;
      }
    }
    // Keep an enclosing scope's sentinel live even if this stream first joins
    // that capture after the inner body has restored its cache.
    scope.observe_stream(stream, joined);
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
      if (parent_ && cache_cleared_) {
        parent_->cache_cleared_ = true;
      }
    });
    std::optional<PoolSegments> segments;
    bool blas_ok = blas_->collect(capture_, !native_, worker_->allocations_, pool_, segments);
    bool lt_ok = lt_->collect(capture_, !native_, worker_->allocations_, pool_, segments);
    if (preparation_error_) {
      std::rethrow_exception(preparation_error_);
    }
    TORCH_CHECK(!blas_->concurrent_default() && !lt_->concurrent_default(),
                "Concurrent default-stream BLAS workspace allocation during conditional capture; "
                "retry graph capture or use an explicit CUDA stream");
    for (const auto& [stream, sizes] : unprepared_) {
      if (is_per_thread_or_default_stream(stream) || in_capture(stream, capture_)) {
        TORCH_CHECK(sizes && !cache_cleared_ && (blas_->watched(stream) || lt_->watched(stream)),
                    "BLAS workspace cache changed inside a captured operator; retry graph capture");
      }
    }
    const bool clear_requires_retry = !native_ || blas_->touched_default() || lt_->touched_default();
    TORCH_CHECK(blas_ok && lt_ok && !(cache_cleared_ && clear_requires_retry),
                "BLAS workspace cache changed inside a captured operator; join side streams before BLAS and retry graph capture");
  }

 private:
  void observe_stream(cudaStream_t stream, bool joined) {
    if (!joined && parent_) {
      parent_->observe_stream(stream, false);
    }
    auto sizes = std::pair(at::cuda::getChosenWorkspaceSize(), at::cuda::getCUDABlasLtWorkspaceSize());
    auto [seen, first] = unprepared_.try_emplace(stream, sizes);
    // Replacing an uncollected entry with a larger one can also retire its address.
    if (seen->second != sizes) {
      seen->second.reset();
    }
    if (first && native_ && !is_per_thread_or_default_stream(stream)) {
      // A stream-specific clear erases its sentinel even on a previously cold
      // stream. An ordinary tensor allocation leaves this evidence intact.
      if (!blas_->watch(stream)) {
        lt_->watch(stream);
      }
    }
  }

  bool unregister() {
    if (callback_ != at::INVALID_CALLBACK_HANDLE) {
      at::removeCallback(callback_);
      callback_ = at::INVALID_CALLBACK_HANDLE;
    }
    std::lock_guard lock(registry_mutex_);
    if (!std::exchange(registered_, false)) {
      return false;
    }
    observing_ = parent_;
    registry_.erase(capture_);
    return true;
  }

  struct FactoryAllocation : at::ObserverContext {
    explicit FactoryAllocation(WorkspaceScope* scope) : previous(std::exchange(factory_, scope)) {}
    ~FactoryAllocation() override { factory_ = previous; }
    WorkspaceScope* previous;
  };

  // Observe nested ATen work on the capturing thread. Foreign threads use
  // their ordinary allocator and workspace lookup, collected at scope close.
  static std::unique_ptr<at::ObserverContext> before_op(const at::RecordFunction& op) {
    auto scope = observing_;
    if (!scope || unchecked_ == scope) {
      return nullptr;
    }
    auto name = std::string_view(op.name());
    if (name.substr(0, 11) == "aten::empty" || name.substr(0, 15) == "aten::new_empty") {
      return std::make_unique<FactoryAllocation>(scope);
    }
    if ((name == "aten::mm" || name == "aten::bmm" || name == "aten::addmm" || name == "aten::baddbmm") &&
        in_capture(c10::cuda::getCurrentCUDAStream(), scope->capture_)) {
      try {
        scope->prepare_current_stream();
      } catch (...) {
        scope->preparation_error_ = std::current_exception();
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
    auto previous = std::exchange(unchecked_, this);
    auto resume = c10::make_scope_exit([previous] { unchecked_ = previous; });
    c10::cuda::CUDAStreamCaptureModeGuard guard(cudaStreamCaptureModeRelaxed);
    auto handle = at::cuda::getCurrentCUDABlasHandle(false);
    auto lt_handle = at::cuda::getCurrentCUDABlasLtHandle();
    auto it = streams_.find(stream);
    if (it != streams_.end() && it->second.ready() && it->second.handle == handle && it->second.lt_handle == lt_handle) {
      return;
    }
    auto& allocator = *c10::cuda::CUDACachingAllocator::get();
    auto bytes = at::cuda::getChosenWorkspaceSize();
    auto lt_bytes = at::cuda::getCUDABlasLtWorkspaceSize();
    auto pool = native_ ? std::optional(pool_) : std::nullopt;
    auto blas = blas_->install(handle, stream, bytes, worker_->allocations_, allocator, pool);
    auto lt = lt_->install(lt_handle, stream, lt_bytes, worker_->allocations_, allocator, pool);
    streams_.insert_or_assign(stream, WorkspaceUse{blas, lt, bytes, lt_bytes, handle, lt_handle});
  }

  std::shared_ptr<ConditionalWorker> worker_;
  c10::CaptureId_t capture_;
  const c10::MempoolId_t pool_;
  bool native_;
  std::atomic<bool> cache_cleared_{false};
  std::optional<ScopedWorkspaceCache> blas_, lt_;
  bool registered_ = false;
  std::map<cudaStream_t, WorkspaceUse> streams_;
  std::map<cudaStream_t, std::optional<std::pair<size_t, size_t>>> unprepared_;
  std::exception_ptr preparation_error_;
  inline static thread_local WorkspaceScope* factory_ = nullptr;
  inline static thread_local WorkspaceScope* unchecked_ = nullptr;
  inline static std::mutex registry_mutex_;
  inline static std::unordered_map<c10::CaptureId_t, WorkspaceScope*> registry_;
  WorkspaceScope* parent_ = nullptr;
  at::CallbackHandle callback_ = at::INVALID_CALLBACK_HANDLE;
  inline static thread_local WorkspaceScope* observing_ = nullptr;
};

}  // namespace pllm
