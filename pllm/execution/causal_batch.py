"""Training-batch ports and the ordinary AdamW transition over them, with worker-bound causal forwards."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Protocol

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint  # pyright: ignore[reportUnknownVariableType]

from pllm.contracts.host_batch import CausalTrainBatch, WeightedRowBatch
from pllm.contracts.parameter_overlay import FieldView, ParameterOverlayFieldBinding
from pllm.contracts.semantic_graph import MathContract, SemanticInputSource, StateEffectKind, StateSelectionInputSource
from pllm.execution.declaration import Call, State, When, native
from pllm.execution.tensor_frame import TensorFrame, Tensors, UpdateOutput
from pllm.execution.tensor_program import TaskOutput, TensorBatch, autograd_loss
from pllm.execution.torch_private import MemoryTrace
from pllm.kernels.label_logprobs import head_logits, label_logprobs, label_scratch_bytes

if TYPE_CHECKING:
    from pllm.execution.tensor_declaration import TensorDeclaration


def _trace_label_workspace(
    trace: MemoryTrace,
    op: Callable[..., torch.Tensor],
    types: tuple[type[torch.Tensor], ...],
    args: tuple[torch.Tensor | float | int, ...],
    kwargs: dict[str, torch.Tensor | float | int],
) -> torch.Tensor:
    # Backward prepends the upstream gradient to the forward operands.
    hidden, weight, _, vocab, _, _ = args[-6:]
    assert isinstance(hidden, torch.Tensor) and isinstance(weight, torch.Tensor) and isinstance(vocab, int)
    result = trace.__torch_dispatch__(op, types, args, {**kwargs})
    assert isinstance(result, torch.Tensor)
    MemoryTrace.reserve(label_scratch_bytes(hidden, weight, vocab))
    return result


# These opaque ops' meta kernels expose only their small outputs. Without this hook MemoryTrace misses
# the [min(rows, 256), vocab] logits scratch.
for _op in ("pllm::label_logprobs", "pllm::label_logprobs_backward"):
    torch.library.register_torch_dispatch(_op, MemoryTrace, _trace_label_workspace)  # pyright: ignore[reportUnknownMemberType]


@dataclass(frozen=True)
class LMHead:
    """Frozen vocabulary projection with the decoder's optional logit soft cap and scale."""

    weight: torch.Tensor
    vocab_size: int
    scale: float
    soft_cap: float | None = None

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.soft_cap is None:
            return head_logits(hidden, self.weight, self.vocab_size, self.scale)
        logits = F.linear(hidden, self.weight)[..., : self.vocab_size]
        return (torch.tanh(logits / self.soft_cap) * self.soft_cap) * self.scale

    def label_logprobs(self, hidden: torch.Tensor, labels: torch.Tensor, ignore_index: int) -> torch.Tensor:
        """[rows] log-probabilities of each row's label, without materializing all rows' logits at once."""
        if self.soft_cap is None:
            return label_logprobs(hidden, self.weight, labels, self.vocab_size, self.scale, ignore_index)
        # Recompute each capped block in backward, keeping only its hidden inputs between passes.
        return torch.cat(
            [
                checkpoint(self._label_block, rows, targets, ignore_index, use_reentrant=False)
                for rows, targets in zip(torch.split(hidden, 256), torch.split(labels, 256), strict=True)
            ]
        )

    def _label_block(self, rows: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> torch.Tensor:
        logits = self(rows).to(torch.promote_types(rows.dtype, torch.float32))
        return -F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction="none")


class CausalForward(Protocol):
    """A bound decoder forward split before its LM head; factors are borrowed from the current invocation."""

    head: LMHead

    def hidden(
        self, ids: torch.Tensor, attention_mask: torch.Tensor | None, factors: tuple[torch.Tensor, ...] | None
    ) -> torch.Tensor:
        """The final normalized hidden states, [batch, tokens, hidden]."""
        ...


CausalBinder = Callable[[tuple[ParameterOverlayFieldBinding, ...]], CausalForward]


@dataclass(frozen=True)
class CausalModel:
    """The method's callable model argument; `base` is the same model without the declared overlay."""

    forward: CausalForward | None
    factors: tuple[torch.Tensor, ...] | None

    def __call__(self, ids: torch.Tensor, *, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [batch, tokens, vocab] in the model dtype."""
        assert self.forward is not None, "bind the causal port in the model-owning worker"
        return self.forward.head(self.forward.hidden(ids, attention_mask, self.factors))

    @property
    def base(self) -> CausalModel:
        """The frozen base model, without the declared overlay."""
        return CausalModel(self.forward, None)

    def token_logprobs(
        self,
        ids: torch.Tensor,
        labels: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Log-probabilities [batch, tokens - 1], in at least FP32, of labels[:, 1:] after each prefix.

        Positions labelled ignore_index read 0. Logits never exist for the whole batch at once, so memory does not
        grow with batch * tokens * vocab as it does when the caller applies log_softmax to model(ids).
        """
        assert self.forward is not None, "bind the causal port in the model-owning worker"
        hidden = self.forward.hidden(ids, attention_mask, self.factors)[:, :-1]
        targets = labels[:, 1:]
        rows = hidden.reshape(-1, hidden.shape[-1])
        return self.forward.head.label_logprobs(rows, targets.reshape(-1), ignore_index).view_as(targets)


TrainingBatch = CausalTrainBatch[torch.Tensor] | WeightedRowBatch[torch.Tensor]


@dataclass(frozen=True)
class CausalPort:
    """A signed batch/state read and its invocation-local argument adapter."""

    source: SemanticInputSource
    adapt: Callable[[TrainingBatch, Tensors], torch.Tensor | CausalModel | None]


_TRAINING_WINDOWS = (When.BEFORE_FORWARD, When.AFTER_SAMPLE, When.HOST_COMPUTE)


def declare_batch_train(
    b: TensorDeclaration,
    name: str,
    state: State,
    *,
    ports: Mapping[str, CausalPort],
    function: Callable[..., torch.Tensor | UpdateOutput | None],
    identity: str,
    when: When,
) -> Call:
    """Bind batch inputs, explicit parameter gradients and the shared AdamW transition.

    The method returns a scalar loss (every row trains), a UpdateOutput whose `changed` flag is a device
    tensor, or None to skip the step.
    """
    if state.declaration.key_fields or when not in _TRAINING_WINDOWS:
        raise ValueError(
            "training on WeightedRowBatch or CausalTrainBatch fields updates one pllm.InstanceState in "
            "Phase.BEFORE_FORWARD or Phase.AFTER_SAMPLE"
        )
    if any(
        isinstance(port.source, StateSelectionInputSource) and port.source.resource != state.declaration.resource
        for port in ports.values()
    ):
        raise ValueError("batch training must read its own optimizer state")
    names = state.parameter_names

    def loss(data: TensorFrame, parameters: Tensors) -> torch.Tensor | None:
        batch = data.step.batch
        if batch is None:
            return None
        assert isinstance(batch, (CausalTrainBatch, WeightedRowBatch))
        result = function(**{key: port.adapt(batch, parameters) for key, port in ports.items()})
        if result is None:
            return None
        if not isinstance(result, UpdateOutput):
            rows = (batch.input_ids if isinstance(batch, CausalTrainBatch) else batch.hidden).shape[0]
            one = torch.ones((), dtype=torch.int64, device=result.device)
            result = UpdateOutput(result, one.bool(), one, one * rows)
        data.training = replace(result, output=result.output.detach())
        return result.output

    def summary(data: TensorFrame) -> TaskOutput:
        training = data.training
        assert training is not None
        return TaskOutput(
            loss_count=1,
            update_mask=training.changed,
            counters=torch.stack((training.update_count, torch.where(training.changed, training.trained_rows, 0))),
        )

    compute = autograd_loss(loss, names, summary)

    call = b.compute(
        name,
        function=compute,
        inputs={key: port.source for key, port in ports.items()},
        outputs=("updated",),
        changes=state,
        effect=StateEffectKind.TRANSITION_MAYBE,
        when=when,
        implementations=(native(identity, "optimizer/adamw@1", "transition/full_root@1"),),
        math=MathContract(
            parameter_gradients=(state.declaration.resource,),
            detached_inputs=tuple(
                key for key, port in ports.items() if not isinstance(port.source, StateSelectionInputSource)
            ),
            reduction="custom",
        ),
    )
    b.publish(call, state, when=when.publication)
    if when is When.HOST_COMPUTE:
        resource = str(state.declaration.resource)
        views = {key: view for (owner, key), view in b.field_views.items() if owner == resource}
        # The caller of a host step reads the updated state (StepResult.parameters): copy the updated version.
        b.compute(
            f"{name}.parameters",
            inputs={"state": state.read()},
            outputs=("parameters",),
            reads=(state.version(call),),
            when=When.HOST_COMMIT,
            function=partial(copy_parameters, resource, views),
        )
    return call


def copy_parameters(resource: str, views: Mapping[str, FieldView], data: TensorFrame, batch: TensorBatch) -> TaskOutput:
    """Hand owned copies of a state's fields, as the training update left them, to the step result."""
    root = batch.parameter_root(resource)
    data.parameters = {key: view.read(root[view.field]).clone() for key, view in views.items()}
    return TaskOutput()
