"""Shared declaration policy for workload effects.

See method_effects for general effects and residual_effects for model-site residuals.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, Literal, Self

import torch

from pllm.contracts.member import MemberDeclaration
from pllm.execution.compile_facts import BackendRequirements
from pllm.execution.declaration import When
from pllm.execution.tensor_frame import Tensors

if TYPE_CHECKING:
    from pllm.execution.workload_lowering import Operation

TrainReduction = Literal["mean", "sum"]
Initializer = Callable[[Tensors, torch.Generator], None]


class Effect:
    """An operation effect owns its declaration and attachment policy."""

    kind: ClassVar[str] = "compute"
    # Whether the effect acts inside the model forward, so it owns request training unless a sampler pairs with it.
    model_effect: ClassVar[bool] = False
    # The phase the effect runs in when no `@pllm.on` names one; None means the author must name it.
    phase: ClassVar[When | None] = None

    state: str = ""

    def description(self) -> MemberDeclaration:
        """The public effect name and its timing settings."""
        return MemberDeclaration(self.kind)

    def requirements(self) -> BackendRequirements:
        """What the backend must provide for this effect, beyond what the method's inputs need."""
        return BackendRequirements()

    @property
    def reads_taps(self) -> bool:
        """Whether the backend taps the rows the method's inputs read."""
        return True

    @property
    def declared_first(self) -> bool:
        """Whether other methods' declarations read what this one declares, so it is declared before them."""
        return False

    def accumulates(self, operation: Operation, field: str) -> bool:
        """Whether this effect carries the field's previous value into its next version."""
        return False

    def declare(self, operation: Operation) -> None:
        operation.tensor()

    def qualify(self, qualify: Callable[[str], str]) -> Self:
        return self

    @property
    def written_state(self) -> str:
        return ""

    @property
    def in_forward_state(self) -> str:
        return ""


def initialize_author_fields(
    initialize: Initializer, names: tuple[str, ...], values: Tensors, generator: torch.Generator
) -> None:
    """Run the author's initializer on the fields it declared, not on the generated pending ones."""
    initialize({name: values[name] for name in names}, generator)
