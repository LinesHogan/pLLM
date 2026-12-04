"""Train sparse table updates while saving only overwritten entries per chunk.
Read sparse_state.py next for duplicate-safe undo and first-order gradients.
"""

import sys
from pathlib import Path

import torch
from torch import Tensor

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pllm_trainkit import SparseChunkOutput, SparseMemoryStats, run_sparse_chunks


def chunk(table: Tensor, x: Tensor, *params: Tensor) -> SparseChunkOutput:
    ids = torch.tensor([3, 7], device=table.device)
    values = (table.index_select(0, ids) * params[0] + x).tanh()
    return SparseChunkOutput(values.sum(0), ids, values)


def report(stats: SparseMemoryStats) -> None:
    assert stats.entries_saved == 16 * 2
    assert stats.dense_equivalent_entries == 16 * 128
    ratio = stats.dense_equivalent_entries / stats.entries_saved
    print(f"undo entries={stats.entries_saved}; dense entries={stats.dense_equivalent_entries}; {ratio:.0f}x fewer")


gen = torch.Generator().manual_seed(0)
table = torch.randn(128, 4, generator=gen, requires_grad=True)
chunks = torch.randn(16, 2, 4, generator=gen, requires_grad=True)
scale = torch.tensor(0.5, requires_grad=True)
y, final = run_sparse_chunks(chunk, table, chunks, scale, inspect=report)
loss = y.square().mean() + final.square().mean()
torch.autograd.backward(loss)
assert table.grad is not None and chunks.grad is not None and scale.grad is not None
print(f"loss={loss.item():.6f}; sparse backward passed (ratio counts undo activations only)")
