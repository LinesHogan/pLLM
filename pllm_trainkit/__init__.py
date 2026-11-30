"""Expose the standalone PyTorch training toolkit's minimal public API.
Read README.md for the five independent training tools and runnable examples.
"""

from pllm_trainkit.overlay import (
    CustomOverlay,
    DenseDelta,
    LowRankAdapter,
    OverlayContext,
    OverlayMode,
    ProjectionOverlay,
    attach_overlay,
)
from pllm_trainkit.recurrence import EquivalenceFailure, EquivalencePass, run_chunked, verify_chunk_equivalence
from pllm_trainkit.scan import affine_scan, associative_scan
from pllm_trainkit.sparse_state import SparseChunkFunction, SparseChunkOutput, SparseMemoryStats, run_sparse_chunks
from pllm_trainkit.surgery import (
    Detached,
    KeepGrad,
    LayerTap,
    ResidualWrapper,
    TapPolicy,
    attach_residual,
    collapse_streams,
    expand_streams,
    run_layers,
)

__all__ = [
    "Detached",
    "KeepGrad",
    "LayerTap",
    "ResidualWrapper",
    "TapPolicy",
    "SparseChunkFunction",
    "SparseChunkOutput",
    "SparseMemoryStats",
    "attach_residual",
    "collapse_streams",
    "expand_streams",
    "run_layers",
    "run_sparse_chunks",
    "CustomOverlay",
    "DenseDelta",
    "EquivalenceFailure",
    "EquivalencePass",
    "LowRankAdapter",
    "OverlayContext",
    "OverlayMode",
    "ProjectionOverlay",
    "affine_scan",
    "associative_scan",
    "attach_overlay",
    "run_chunked",
    "verify_chunk_equivalence",
]
