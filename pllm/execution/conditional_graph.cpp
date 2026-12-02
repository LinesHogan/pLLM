// Track the device and pinned allocator registrations across Torch's conditional
// capture switches. Other graphs may concurrently release references to the pool.
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAGraph.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "conditional_worker.h"

namespace {
using c10::MempoolId_t;
namespace allocator = c10::cuda::CUDACachingAllocator;

struct CapturePool : at::cuda::CUDAGraph {
  static MempoolId_t current() {
    return get_currently_capturing_graph()->*(&CapturePool::mempool_id_);
  }
};

// Torch removes its registry entry before ending the child capture, but pops
// its stream guard only after that call succeeds. Keep the enclosing depth so
// a failed nested node cannot pop an enclosing stream or leave a guard for GC.
struct ChildCapture : at::cuda::CUDAGraph {
  struct State {
    CUDAGraph* graph;
    size_t depth;

    std::optional<c10::CaptureId_t> child_id() const {
      if ((graph->*(&ChildCapture::conditional_node_streams_)).size() > depth) {
        return (graph->*(&ChildCapture::conditional_graph_capture_ids_)).top();
      }
      return std::nullopt;
    }

    void discard() const {
      auto& streams = graph->*(&ChildCapture::conditional_node_raw_streams_);
      auto& guards = graph->*(&ChildCapture::conditional_node_streams_);
      auto& ids = graph->*(&ChildCapture::conditional_graph_capture_ids_);
      if (streams.size() > depth) {
        auto stream = streams.top().stream;
        cudaStreamCaptureStatus status;
        C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
        if (status != cudaStreamCaptureStatusNone) {
          // Invalidated capture is over even when EndCapture reports its error.
          auto result = cudaStreamEndCapture(stream, nullptr);
          if (result != cudaErrorStreamCaptureInvalidated) {
            C10_CUDA_CHECK(result);
          }
        }
        if (status != cudaStreamCaptureStatusNone || guards.size() > depth) {
          allocator::markCaptureEnd(graph->*(&ChildCapture::capture_dev_));
        }
        if (guards.size() > depth) {
          guards.pop();
        }
        if (ids.size() > depth) {
          ids.pop();
        }
        streams.pop();
      }
    }

    void unwind() const {
      if (child_id()) {
        auto& streams = graph->*(&ChildCapture::conditional_node_raw_streams_);
        cudaStreamCaptureStatus status;
        C10_CUDA_CHECK(cudaStreamIsCapturing(streams.top().stream, &status));
        if (status != cudaStreamCaptureStatusNone) {
          // A caller may have raised before entering Torch's end method.
          // Its normal end also unregisters the ID and reopens both allocators.
          try {
            graph->end_capture_to_conditional_node();
          } catch (...) {
            discard();
            throw;
          }
        }
      }
      discard();
    }
  };

  static State current() {
    auto* graph = get_currently_capturing_graph();
    return {graph, (graph->*(&ChildCapture::conditional_node_streams_)).size()};
  }
};

void release_host(MempoolId_t pool) {
  at::getHostAllocator(at::kCUDA)->release_pool(pool);
}

struct Registration {
  c10::DeviceIndex device;
  MempoolId_t pool;
  bool host;
  std::weak_ptr<c10::CaptureId_t> incoming;

  void end() const {
    if (host) {
      at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(pool);
    } else {
      allocator::endAllocateToPool(device, pool);
    }
  }

  void install(c10::CaptureId_t capture, bool replace) {
    auto id = std::make_shared<c10::CaptureId_t>(capture);
    auto matches = [id](cudaStream_t stream) {
      return c10::cuda::captureIdMayInitCtx(stream) == *id;
    };
    if (host) {
      std::function<bool(c10::Stream)> pinned = [matches](c10::Stream stream) {
        return matches(c10::cuda::CUDAStream(c10::cuda::CUDAStream::UNCHECKED, stream));
      };
      if (replace) {
        end();
      }
      at::getHostAllocator(at::kCUDA)->begin_allocate_to_pool(pool, std::move(pinned));
      release_host(pool);
    } else {
      std::function<bool(cudaStream_t)> filter = [id, matches](cudaStream_t stream) {
        bool joined = matches(stream);
        pllm::WorkspaceScope::check_allocation(*id, stream, joined);
        return joined;
      };
      if (replace) {
        end();
      }
      allocator::beginAllocateToPool(device, pool, std::move(filter));
      allocator::releasePool(device, pool);
    }
    // The filter is the sole strong owner. Torch drops it when it ends this
    // registration, independently of any sibling graph resetting the pool.
    incoming = id;
  }

  bool recover(c10::CaptureId_t parent) {
    const bool removed = incoming.expired();
    bool active = true;
    try {
      end();
    } catch (const c10::Error& error) {
      if (error.msg() != "endAllocatePool: not currently recording to mempool_id") {
        throw;
      }
      active = false;
    }
    install(parent, false);  // the parent may already be invalidated
    return removed && active;
  }
};

Registration mark_registration(c10::DeviceIndex device, MempoolId_t pool, bool host, c10::CaptureId_t capture) {
  Registration registration{device, pool, host, {}};
  registration.install(capture, true);
  return registration;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  pybind11::class_<Registration>(module, "Registration")
      .def("recover", &Registration::recover);
  pybind11::class_<ChildCapture::State>(module, "ChildCapture")
      .def("child_id", &ChildCapture::State::child_id)
      .def("unwind", &ChildCapture::State::unwind);
  module.def("child_capture", &ChildCapture::current);
  module.def("capture_id", [] { return c10::cuda::currentStreamCaptureIdMayInitCtx().value(); });
  module.def("capture_pool", &CapturePool::current);
  module.def("mark_host", [](c10::DeviceIndex device, MempoolId_t pool, c10::CaptureId_t capture) {
    return mark_registration(device, pool, true, capture);
  });
  module.def("mark_device", [](c10::DeviceIndex device, MempoolId_t pool, c10::CaptureId_t capture) -> std::optional<Registration> {
    // cudaMallocAsync does not retain its filter or count device pool references.
    if (allocator::get()->name() == "cudaMallocAsync") {
      return std::nullopt;
    }
    return mark_registration(device, pool, false, capture);
  });
  module.def("release_device", &allocator::releasePool);
  module.def("release_host", &release_host);
  using pllm::ConditionalWorker;
  pybind11::class_<pllm::WorkspaceScope, pllm::WorkspaceScope::Ptr>(module, "WorkspaceScope")
      .def("enter_op", &pllm::WorkspaceScope::enter_op)
      .def("leave_op", &pllm::WorkspaceScope::leave_op)
      .def("close", &pllm::WorkspaceScope::close);
  pybind11::class_<ConditionalWorker, std::shared_ptr<ConditionalWorker>>(module, "Worker")
      .def(pybind11::init<>())
      .def("stream", &ConditionalWorker::stream)
      .def("retain_graph", &ConditionalWorker::retain_graph)
      .def("workspaces", [](std::shared_ptr<ConditionalWorker> worker) {
        return pllm::WorkspaceScope::open(std::move(worker), CapturePool::current());
      });
}
