// Torch's conditional capture reopens the device and pinned allocators together.
// Python exposes only the device allocator's release. Use the installed headers
// for the host allocator's virtual interface and the active graph's pool id.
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
    // CUDAGraph::pool() can be called only after capture_end. A typed
    // pointer to the protected member also works on the live base object.
    return get_currently_capturing_graph()->*(&CapturePool::mempool_id_);
  }
};

std::optional<int> use_count(c10::DeviceIndex device, MempoolId_t pool) {
  // cudaMallocAsync's releasePool is a no-op. It has no device pool
  // reference count, but the pinned allocator still reopens its pool.
  if (allocator::get()->name() == "cudaMallocAsync") {
    return std::nullopt;
  }
  return allocator::getPoolUseCount(device, pool);
}

void release_host(MempoolId_t pool) {
  at::getHostAllocator(at::kCUDA)->release_pool(pool);
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("capture_pool", &CapturePool::current);
  module.def("use_count", &use_count);
  module.def("release_device", &allocator::releasePool);
  module.def("release_host", &release_host);
  bind_conditional_worker(module);
}
