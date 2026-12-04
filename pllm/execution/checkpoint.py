"""Read declared frozen state from safetensors checkpoints for state initialization."""

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import torch

from pllm.contracts.checkpoint import (
    SafetensorsIndex as SafetensorsIndex,
    checkpoint_files as checkpoint_files,
    resolve_checkpoint_dir as resolve_checkpoint_dir,
)


def checkpoint_directory(model: str, revision: str | None = None) -> str:
    """Resolve the local snapshot that the model loader has already downloaded."""
    return str(resolve_checkpoint_dir(model, revision, local_only=True))


def initialize_checkpoint(
    checkpoint: str,
    names: tuple[str, ...],
    root: tuple[torch.Tensor, ...],
    generator: torch.Generator,
    *,
    state: str = "",
) -> None:
    """Copy the named tensors, rejecting mismatched shapes at the initialization boundary."""
    values = checkpoint_tensors(checkpoint, names, state=state)
    for name, destination in zip(names, root, strict=True):
        value = values[name]
        if value.shape != destination.shape:
            raise ValueError(
                f"tensor {name!r} in checkpoint {checkpoint!r} has shape {tuple(value.shape)}; adjust the declared field shape to match it"
            )
        destination.copy_(value)


def checkpoint_tensors(checkpoint: str, names: tuple[str, ...], *, state: str = "") -> dict[str, torch.Tensor]:
    """Read named tensors from one safetensors file or a sharded model snapshot."""
    from safetensors import safe_open

    paths = checkpoint_files(checkpoint, names, state=state)
    values: dict[str, torch.Tensor] = {}
    with ExitStack() as stack:
        handles = {
            path: stack.enter_context(safe_open(path, framework="pt", device="cpu")) for path in dict.fromkeys(paths)
        }
        for name, path in zip(names, paths, strict=True):
            values[name] = handles[path].get_tensor(name)
    return values


@dataclass(frozen=True)
class PretrainedFile:
    """A state weight file and the identity its declaration signed; used again when binding."""

    path: str
    state: str
    sha256: str

    @classmethod
    def read(cls, path: str, state: str) -> "PretrainedFile":
        """Identify a safetensors file at the authoring boundary, before an engine starts."""
        if not Path(path).is_file():
            raise ValueError(
                f"pllm.Pretrained({path!r}) for state {state!r} does not exist; "
                "save it with safetensors.torch.save_file before make_llm"
            )
        if Path(path).suffix != ".safetensors":
            raise ValueError("pllm.Pretrained needs a .safetensors file; save it with safetensors.torch.save_file")
        with open(path, "rb") as stream:
            return cls(path, state, file_digest(stream, "sha256").hexdigest())

    def verify(self) -> None:
        """Reject rewritten weights rather than run values absent from the workload identity."""
        if self != self.read(self.path, self.state):
            raise ValueError(f"{self.path} changed after make_llm hashed it; do not rewrite it while the engine starts")

    @property
    def source(self) -> str:
        """The exact weight provenance displayed by explain."""
        return f"pretrained {self.path} sha256 {self.sha256} ({Path(self.path).stat().st_size} bytes)"

    def initialize(
        self, names: tuple[str, ...], fields: Mapping[str, torch.Tensor], generator: torch.Generator
    ) -> None:
        """Seed logical field views using the same loader as base checkpoint states."""
        self.verify()
        initialize_checkpoint(self.path, names, tuple(fields[name] for name in names), generator, state=self.state)

    def module_values(self) -> dict[str, torch.Tensor]:
        """Read the complete state dict so strict module loading also rejects unexpected names."""
        from safetensors import safe_open

        self.verify()
        with safe_open(self.path, framework="pt", device="cpu") as tensors:
            names = tuple(tensors.keys())
        return checkpoint_tensors(self.path, names, state=self.state)
