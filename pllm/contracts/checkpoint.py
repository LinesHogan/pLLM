"""Safetensors checkpoint index and shard path resolution shared by workloads and execution."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from cattrs import structure


@dataclass(frozen=True)
class SafetensorsIndex:
    """Parsed `model.safetensors.index.json` weight-to-shard mapping."""

    weight_map: dict[str, str]

    @classmethod
    def read(cls, path: Path) -> SafetensorsIndex:
        return structure(json.loads(path.read_text(encoding="utf-8")), cls)


def resolve_checkpoint_dir(model: str, revision: str | None = None, *, local_only: bool = False) -> Path:
    """Resolve a local directory or HF snapshot, respecting the loader's offline policy."""
    path = Path(model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download  # pyright: ignore[reportUnknownVariableType]

    return Path(
        snapshot_download(
            model,
            revision=revision,
            local_files_only=local_only,
            # vLLM cached only weights and JSON configs, so an unfiltered offline lookup fails on README and extras.
            # Online preparation downloads the full snapshot.
            allow_patterns=["*.safetensors", "*.json"] if local_only else None,
        )
    )


def checkpoint_files(checkpoint: str, names: tuple[str, ...], *, state: str = "") -> tuple[Path, ...]:
    """Validate declared names before vLLM can reject other, undeclared checkpoint tensors."""
    from safetensors import safe_open

    directory = Path(checkpoint)
    index = directory / "model.safetensors.index.json"
    shards = SafetensorsIndex.read(index).weight_map if index.is_file() else {}
    paths = tuple(
        directory if directory.is_file() else directory / shards.get(name, "model.safetensors") for name in names
    )
    keys_by_path: dict[Path, frozenset[str]] = {}
    ordered_keys_by_path: dict[Path, tuple[str, ...]] = {}
    for name, path in zip(names, paths, strict=True):
        missing = f"tensor {name!r} is missing from checkpoint {checkpoint!r}; use a checkpoint containing it"
        if not checkpoint or not path.is_file():
            raise ValueError(missing)
        keys = keys_by_path.get(path)
        if keys is None:
            with safe_open(path, framework="pt", device="cpu") as tensors:
                ordered = tuple(tensors.keys())
            keys = frozenset(ordered)
            keys_by_path[path] = keys
            ordered_keys_by_path[path] = ordered
        if name not in keys:
            raise ValueError(
                f"{checkpoint} has no tensor {name!r} for state {state!r}; it holds {ordered_keys_by_path[path]}. "
                "Name the fields like the saved tensors, or save the tensors under the field names"
                if state
                else missing
            )
    return paths
