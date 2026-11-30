"""Tensor mapping used by the runner and workload testing helpers."""

import torch

def get_accelerator_view_from_cpu_tensor(cpu_tensor: torch.Tensor) -> torch.Tensor: ...
