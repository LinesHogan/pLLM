// Own the stream and library scratch used by a CUDA graph's conditional bodies.
#pragma once

#include <ATen/cuda/CUDAContextLight.h>
#include <c10/core/thread_pool.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <pybind11/pybind11.h>

#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace pllm {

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
      (void)cleanup_thread();
    }

    static c10::ThreadPool& cleanup_thread() {
      static c10::ThreadPool pool(1);
      return pool;
    }

    static void CUDART_CB release(void* ptr) {
      cleanup_thread().run([ptr] { delete static_cast<GraphReference*>(ptr); });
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
      // In Torch 2.13 the cache owns a DataPtr per (BLAS handle, raw stream).
      // Transfer that owner to the graph. A cache flush can then discard its
      // lookup entry while replays continue to use the same allocation.
      auto& allocation = it->second.first;
      if (allocation.get_context()) {
        c10::DataPtr borrowed(allocation.get(), allocation.device());
        allocations_.push_back(std::move(allocation));
        allocation = std::move(borrowed);
      }
      // Only our exclusive stream may keep a borrowed pointer between branches.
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
  std::vector<c10::DataPtr> allocations_;
};

}  // namespace pllm

inline void bind_conditional_worker(pybind11::module_& module) {
  using pllm::ConditionalWorker;
  pybind11::class_<ConditionalWorker, std::shared_ptr<ConditionalWorker>>(module, "Worker")
      .def(pybind11::init<>())
      .def("stream", &ConditionalWorker::stream)
      .def("retain_graph", &ConditionalWorker::retain_graph)
      .def("collect_workspaces", &ConditionalWorker::collect_workspaces);
}
