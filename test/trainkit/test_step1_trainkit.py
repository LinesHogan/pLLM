"""Verify the package firewall and CPU examples from a copied standalone tree.
Read test_overlay.py, test_recurrence.py, and test_scan.py for numerical coverage.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.check_import_layers import scan_trainkit_file

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "source",
    [
        "import pllm",
        "import vllm",
        "import triton",
        "import cattrs",
        "import cloudpickle",
        "from torch import _inductor",
        "from torch._inductor import config",
        "import torch._inductor.config",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import pllm",
        "def hidden():\n    import numpy",
        "from .. import outside",
    ],
)
@pytest.mark.parametrize("filename", ["__init__.py", "module.py", "examples/example.py"])
def test_allowlist_rejects_every_scope(tmp_path: Path, source: str, filename: str) -> None:
    root = tmp_path / "pllm_trainkit"
    path = root / filename
    path.parent.mkdir(parents=True)
    # A relative escape from examples needs one additional level.
    if filename.startswith("examples/"):
        source = source.replace("from .. ", "from ... ")
    path.write_text(source)
    assert scan_trainkit_file(path, root)


def test_allowlist_accepts_only_allowed_roots(tmp_path: Path) -> None:
    root = tmp_path / "pllm_trainkit"
    root.mkdir()
    path = root / "__init__.py"
    path.write_text(
        "import sys, math, torch\nfrom . import scan\nfrom torch import Tensor\nfrom pllm_trainkit import overlay"
    )
    assert scan_trainkit_file(path, root) == []
    for file in (ROOT / "pllm_trainkit").rglob("*.py"):
        assert scan_trainkit_file(file, ROOT / "pllm_trainkit") == []


@pytest.mark.parametrize(
    "example",
    [
        "01_residual_and_looped_depth.py",
        "02_fast_weight_overlay_ttt.py",
        "03_dual_chunk_equivalence.py",
        "04_sparse_state_undo_log.py",
        "05_differentiable_scan.py",
    ],
)
def test_copied_examples_and_no_serving_imports(tmp_path: Path, example: str) -> None:
    copied = tmp_path / "pllm_trainkit"
    shutil.copytree(ROOT / "pllm_trainkit", copied, ignore=shutil.ignore_patterns("__pycache__"))
    script = (
        "import runpy, sys; "
        f"sys.path.insert(0, {str(tmp_path)!r}); "
        f"runpy.run_path({str(copied / 'examples' / example)!r}, run_name='__main__'); "
        "assert not any(n == 'pllm' or n.startswith('pllm.') for n in sys.modules)"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=90
    )
    assert result.returncode == 0, result.stdout + result.stderr
    direct = subprocess.run(
        [sys.executable, "-I", str(copied / "examples" / example)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert direct.returncode == 0, direct.stdout + direct.stderr


def test_repository_firewall() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/check_import_layers.py")],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "zero runtime violations" in result.stdout
