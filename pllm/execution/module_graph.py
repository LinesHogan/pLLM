"""Run module calls with parameter-backed state for tensor tasks."""

from collections.abc import Callable, Iterator

import torch
from torch.func import functional_call, vmap


def _views(module: torch.nn.Module, flat: torch.Tensor) -> Iterator[tuple[str, torch.Tensor]]:
    parameters = tuple(module.named_parameters())
    # Split joins disjoint gradients once; separate narrows each build and add a full zero-padded gradient.
    views = torch.split(flat, [parameter.numel() for _, parameter in parameters], dim=-1)
    for (name, parameter), view in zip(parameters, views, strict=True):
        yield name, view.view((*flat.shape[:-1], *parameter.shape))


class _Method(torch.nn.Module):
    """Expose one method of the wrapped module as `forward`, so `functional_call` can reach it."""

    def __init__(self, module: torch.nn.Module, method: str) -> None:
        super().__init__()
        self.module = module
        self.method = method

    def forward(self, *args: torch.Tensor) -> torch.Tensor:
        return getattr(self.module, self.method)(*args)


class ModuleCall:
    """The module as an operation sees it: calls use the state's parameters, one set per row for request state."""

    def __init__(self, module: torch.nn.Module, flat: torch.Tensor, per_row: bool) -> None:
        self._module, self._flat, self._per_row = module, flat, per_row

    def __call__(self, *args: torch.Tensor) -> torch.Tensor:
        return self._run(self._module, "", args)

    def to(self, device: torch.device) -> "ModuleCall":
        """Copy parameter values for a device replay while retaining the declared module code."""
        return ModuleCall(self._module, self._flat.to(device), self._per_row)

    def __getattr__(self, method: str) -> Callable[..., torch.Tensor]:
        if method.startswith("_"):
            raise AttributeError(method)
        wrapper = _Method(self._module, method)
        return lambda *args: self._run(wrapper, "module.", args)

    def _run(self, module: torch.nn.Module, prefix: str, args: tuple[torch.Tensor, ...]) -> torch.Tensor:
        def call(flat: torch.Tensor, *call_args: torch.Tensor) -> torch.Tensor:
            parameters = {prefix + name: view for name, view in _views(self._module, flat)}
            return functional_call(
                module, parameters, tuple(arg.to(flat.dtype) if arg.is_floating_point() else arg for arg in call_args)
            )

        def row(flat: torch.Tensor, *row_args: torch.Tensor) -> torch.Tensor:
            # The module sees a batch of one row, as it would in ordinary PyTorch code.
            return call(flat, *(arg.unsqueeze(0) for arg in row_args)).squeeze(0)

        return vmap(row)(self._flat, *args) if self._per_row else call(self._flat, *args)
