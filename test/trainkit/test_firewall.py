"""Package firewall and CPU examples in an isolated standalone tree."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools import check_import_layers
from tools.check_import_layers import scan_trainkit_file

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "filename,source",
    [
        ("__init__.py", "import pllm"),
        ("module.py", "from torch import _inductor"),
        ("module.py", "from torch._inductor import config"),
        ("module.py", "import torch._inductor.config"),
        ("module.py", "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import pllm"),
        ("module.py", "def hidden():\n    import numpy"),
        ("examples/example.py", "from ... import outside"),
    ],
)
def test_allowlist_rejects_every_scope(tmp_path: Path, filename: str, source: str) -> None:
    root = tmp_path / "pllm_trainkit"
    path = root / filename
    path.parent.mkdir(parents=True)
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


def test_copied_examples_and_no_serving_imports(tmp_path: Path) -> None:
    copied = tmp_path / "pllm_trainkit"
    shutil.copytree(ROOT / "pllm_trainkit", copied, ignore=shutil.ignore_patterns("__pycache__"))
    script = """
import runpy, sys
from pathlib import Path
original_path = sys.path.copy()
for filename in sys.argv[1:]:
    sys.path[:] = original_path
    for name in tuple(sys.modules):
        if name == "pllm_trainkit" or name.startswith("pllm_trainkit."):
            del sys.modules[name]
    runpy.run_path(filename, run_name="__main__")
    assert Path(sys.modules["pllm_trainkit"].__file__).resolve().parent == Path.cwd() / "pllm_trainkit"
    assert sys.path[0] == str(Path.cwd())
    assert not any(n == "pllm" or n.startswith("pllm.") for n in sys.modules)
"""
    examples = sorted((copied / "examples").glob("[0-9][0-9]_*.py"))
    assert len(examples) == 5
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, *examples],
        cwd=tmp_path,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_repository_firewall(capsys) -> None:
    assert check_import_layers.main() == 0
    assert "zero runtime violations" in capsys.readouterr().out
