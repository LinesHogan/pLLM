"""Run one episode with either a native CPU step driver or the vLLM streaming engine."""

import base64
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

import numpy as np
import torch
from vllm import SamplingParams

import pllm
from pllm import testing
from pllm.backends.vllm.architecture import hidden_binding
from pllm.backends.vllm.runtime import AsyncPromptInput
from pllm.backends.vllm.serving import AsyncVllmLlm, ResumableSequence, SpeculativeTrial
from pllm.contracts.hidden_locator import HiddenSite
from pllm.contracts.packed_hidden import HiddenRowBatch, HiddenRows
from pllm.contracts.request_identity import RequestIdentity
from pllm.execution.step_driver import StepDriver
from pllm.execution.step_input import StepInput
from pllm.execution.tensor_frame import StepResult
from pllm.execution.trace import TraceEventKind, TraceSelection, TraceSnapshot

from .sandbox import SAMPLE_RATE
from .sensors import WIDTH, Color, Observation, Point, button, voice_cue
from .workload import OpenSkydiveWorkload

OMNI = "Qwen/Qwen2.5-Omni-3B"


@dataclass(frozen=True)
class Decision:
    color: Color | None
    point: Point | None
    logits: tuple[float, ...]
    token_ids: tuple[int, ...] = ()

    @property
    def probabilities(self) -> tuple[float, ...]:
        return tuple(float(v) for v in torch.tensor(self.logits).softmax(0))


class SequenceBackend(Protocol):
    name: str
    prefix: int
    state_parity: bool | None
    greedy_parity: bool | None

    async def start(self, *, apc: bool) -> None: ...
    async def advance(self, observation: Observation, *, fresh: bool = False) -> Decision: ...
    async def begin_trial(self) -> None: ...
    async def discard(self) -> None: ...
    async def promote(self) -> None: ...
    async def verify(self) -> None: ...
    async def close(self) -> None: ...


class CpuDriverBackend:
    """One logical token per sensor row. Only the transformer and its tokenizer are simulated."""

    name = "cpu-driver"

    def __init__(self, workload: OpenSkydiveWorkload = OpenSkydiveWorkload()):
        self.workload = workload
        layers = max(2, abs(workload.probe_layer or 0) + 1)
        self.binding = (
            testing.final_hidden_binding(layers)
            if workload.probe_layer is None
            else hidden_binding(workload.probe_layer, HiddenSite.RESIDUAL, layers)
        )
        self.facts = testing.backend_facts(
            WIDTH, (self.binding,), layer_count=layers, max_lineages=4, memory_bytes=1 << 20
        )
        self.parent = RequestIdentity("parent", 0, 0, "desktop")
        self.child = RequestIdentity("child", 1, 0, "private")
        self._driver: StepDriver | None = None
        self.prefix = 0
        self.state_parity: bool | None = None
        self.greedy_parity: bool | None = None
        self.history: list[tuple[Observation, Decision]] = []
        self.draft: tuple[Observation, Decision] | None = None
        self.trial = False
        self.forward_calls = 0

    @property
    def driver(self) -> StepDriver:
        assert self._driver is not None, "CpuDriverBackend.start() must succeed before accessing driver"
        return self._driver

    async def start(self, *, apc: bool) -> None:
        self.apc = apc
        facts, declaration = self.workload.specialize(self.facts, pllm.ExecutionOptions())
        attachment = self.workload.plan_backend(facts, declaration)
        self._driver = StepDriver(testing.compile_execution(self.workload, self.facts), attachment)
        self._admit(self.parent)

    def _admit(self, identity: RequestIdentity, key: str = "") -> None:
        self.driver.stage_online(identity, import_key=key)
        self.driver.schedule((), (), (identity.request_id,))

    def snapshot(self, identity: RequestIdentity | None = None) -> bytes:
        """Read the actual page contents, including the step counter, before retiring the route."""
        execution = self.driver.execution
        (ref,) = set(execution.latest((identity or self.parent,))) - set(execution.latest(()))
        return b"".join(t.numpy().tobytes() for t in execution.snapshot(ref))

    def _step(self, identity: RequestIdentity, offset: int, observation: Observation) -> Decision:
        driver = self.driver
        # Without APC the child replays the prefix. Its seeded frontier masks these writes.
        computed = 0 if identity == self.child and not self.apc else offset
        sampler = driver.labeler.prepare(
            np.array([offset + 1 - computed], np.int32),
            np.array([offset + 1], np.int32),
            np.array([computed], np.int32),
            np.array([driver.labeler.ids[identity.request_id]], np.int64),
            driver.next_step_id,
            keep=True,
        )
        rows = sampler.row_batch
        tap = HiddenRows(self.binding, observation.features(), np.zeros(offset + 1 - computed, np.int64))
        step = StepInput(rows, sampler, HiddenRowBatch(rows, (tap,)))
        driver.begin(step, None)
        driver.after_forward(step, None)
        driver.sample(None, None)
        result = driver.commit()
        if not isinstance(result, StepResult) or result.decision is None or result.decision.positions != (offset,):
            raise RuntimeError("expected exactly one fresh prefill decision")
        color = voice_cue(observation.audio)
        point = button(observation.frame, color) if color else None
        return Decision(color, point, tuple(float(v) for v in result.decision.values[0]))

    async def advance(self, observation: Observation, *, fresh: bool = False) -> Decision:
        if fresh and self.prefix:
            self.driver.finish_call()
            self.driver.execution.retire_dormant()
            self._admit(self.parent)
            self.prefix = 0
            self.history.clear()
        self.forward_calls += 1
        decision = self._step(self.child if self.trial else self.parent, self.prefix, observation)
        if self.trial:
            self.draft = observation, decision
        else:
            self.history.append((observation, decision))
            self.prefix += 1
        return decision

    async def begin_trial(self) -> None:
        self.before = self.snapshot()
        self.driver.begin_trial("suffix", self.parent.route, self.child.route, self.prefix, "control")
        self.trial = True
        self._admit(self.child, "control")

    async def discard(self) -> None:
        self.driver.discard_trial("suffix")
        self.state_parity = self.snapshot() == self.before
        self.trial = False
        self.draft = None

    async def promote(self) -> None:
        if self.draft is None:
            raise RuntimeError("missing candidate")
        proposed = self.snapshot(self.child)
        self.driver.promote_trial("suffix")
        self.state_parity = self.snapshot() == proposed
        self.history.append(self.draft)
        self.trial = False
        self.draft = None
        self.prefix += 1

    async def verify(self) -> None:
        if self.state_parity is None or len(self.history) < 2:
            return
        oracle = RequestIdentity("oracle", 2, 0, "oracle")
        self._admit(oracle)
        self.greedy_parity = all(
            self._step(oracle, i, obs) == expected for i, (obs, expected) in enumerate(self.history)
        )
        self.state_parity &= self.snapshot(oracle) == self.snapshot()

    async def close(self) -> None:
        if self._driver is None:
            return
        driver = self._driver
        try:
            if self.trial:
                await self.discard()
            driver.finish_call()
            driver.release()
        finally:
            self._driver = None
            driver.close()


def model_config(model: str, *, apc: bool) -> pllm.ModelConfig:
    """cuda_graphs=False maps to vLLM enforce_eager=True; chunked prefill caps profiling activation peaks."""
    return pllm.ModelConfig(
        model,
        max_model_len=2048,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        gpu_memory_utilization=0.49,
        cuda_graphs=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=apc,
        execution=pllm.ExecutionOptions(publish_lag=0),
        limit_mm_per_prompt={"image": 2, "audio": 2, "video": 0} if "omni" in model.lower() else None,
    )


def prompt(
    observation: Observation, *, omni: bool, continuation: bool, append_newline: bool = True
) -> AsyncPromptInput:
    """Separate image/audio spans preserve the placeholder hashes on shadow replay."""
    opening = ("<|im_end|>\n" if continuation else "") + "<|im_start|>user\n"
    cue = voice_cue(observation.audio)
    instruction = (
        f"Latest synthesized voice cue: {cue}. Select the requested invoice. Reply with just A for BLUE or B for GREEN."
        if cue
        else "Remember this desktop. Reply OK."
    )
    ending = instruction + "<|im_end|>\n<|im_start|>assistant"
    if append_newline:
        ending += "\n"
    if not omni:
        return f"{opening}Buttons: BLUE {button(observation.frame, 'BLUE')}, GREEN {button(observation.frame, 'GREEN')}. {ending}"
    image = "<|vision_start|><|IMAGE|><|vision_end|>\n" if observation.send_image else ""
    audio = "<|audio_bos|><|AUDIO|><|audio_eos|>\n" if observation.audio.size else ""
    return {
        "prompt": opening + image + audio + ending,
        "multi_modal_data": {
            **({"image": observation.frame} if image else {}),
            **({"audio": (observation.audio, SAMPLE_RATE)} if audio else {}),
        },
    }


def retired_fields(trace: TraceSnapshot, route: str) -> dict[str, str]:
    """Compare encoded tensor bytes without tolerances. Never certify a truncated snapshot."""
    fields: dict[str, str] = {}
    for event in trace.events:
        if event.kind != TraceEventKind.RETIRE or not event.tensor_name or event.tensor_data is None:
            continue
        if event.identities[0].route == route:
            if event.tensor_shape != event.source_shape:
                raise RuntimeError("truncated route snapshot")
            fields[event.tensor_name] = event.tensor_data
    # Both instance fields and both route fields are recorded at retirement.
    if len(fields) != 4:
        raise RuntimeError("incomplete retirement trace")
    return fields


def _fields_match_apc(name: str, left: str, right: str) -> bool:
    if left == right:
        return True
    if name != "state 0.0":
        return False
    a = torch.frombuffer(bytearray(base64.b64decode(left)), dtype=torch.float32)
    b = torch.frombuffer(bytearray(base64.b64decode(right)), dtype=torch.float32)
    cos = float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
    return cos > 0.999 and bool(torch.allclose(a, b, atol=1.0, rtol=0.05))


class PllmSequenceBackend:
    """One parked sequence. The model chooses a color and the executor grounds it in the supplied image."""

    def __init__(
        self,
        model: str = OMNI,
        workload: OpenSkydiveWorkload = OpenSkydiveWorkload(),
        *,
        engine: AsyncVllmLlm | None = None,
    ):
        self.name = model
        self.workload = workload
        self.engine = engine
        self.stack = AsyncExitStack()
        self.sequences = AsyncExitStack()
        self.prefix = 0
        self.trial: SpeculativeTrial | None = None
        self.state_parity: bool | None = None
        self.greedy_parity: bool | None = None
        self._apc = False
        self.discarded = False
        self.history: list[tuple[Observation, Decision]] = []

    async def start(self, *, apc: bool) -> None:
        self._apc = apc
        if self.engine is None:
            llm = pllm.make_async_llm(model_config(self.name, apc=apc), workload=self.workload)
            self.engine = await self.stack.enter_async_context(llm)
        self.parent = await self._sequence()

    async def _sequence(self) -> ResumableSequence:
        assert self.engine is not None
        return await self.sequences.enter_async_context(self.engine.sequence(route=uuid4().hex))

    async def _generate(self, seq: ResumableSequence | SpeculativeTrial, obs: Observation) -> Decision:
        await seq.append_media(
            prompt(obs, omni="omni" in self.name.lower(), continuation=bool(seq.history.prefix), append_newline=False)
        )
        # Qwen2.5 newline, then one constrained greedy command token (A / B).
        await seq.append_tokens([198])
        cue = voice_cue(obs.audio)
        params = SamplingParams(temperature=0, allowed_token_ids=[32, 33] if cue else None)
        unit = await seq.advance(max_new_tokens=1, sampling_params=params)
        (decision,) = unit.decisions
        (scores,) = decision.scores
        color: Color | None = None
        if cue:
            if unit.token_ids not in ((32,), (33,)):
                raise RuntimeError("invalid command token")
            color = "BLUE" if unit.token_ids == (32,) else "GREEN"
        return Decision(color, button(obs.frame, color) if color else None, scores, unit.token_ids)

    async def advance(self, observation: Observation, *, fresh: bool = False) -> Decision:
        if fresh and self.prefix:
            await self.sequences.aclose()
            self.parent = await self._sequence()
            self.history.clear()
        decision = await self._generate(self.trial or self.parent, observation)
        if self.trial is None:
            self.history.append((observation, decision))
            self.prefix = self.parent.history.prefix
        return decision

    async def begin_trial(self) -> None:
        self.trial = await self.sequences.enter_async_context(self.parent.begin_trial(max_tokens=1))

    async def discard(self) -> None:
        assert self.trial is not None
        await self.trial.discard()
        self.discarded = True
        self.trial = None

    async def promote(self) -> None:
        assert self.trial is not None
        accepted = await self.trial.promote()
        self.prefix = accepted.committed_prefix
        self.trial = None

    async def verify(self) -> None:
        if not self.discarded:
            return
        assert self.engine is not None
        oracle = await self._sequence()
        replay = [await self._generate(oracle, obs) for obs, _ in self.history]
        expected = [decision for _, decision in self.history]
        if self._apc:
            # Cold-prefill parent vs APC-hit oracle uses different BF16 FlashAttention reductions;
            # require exact greedy token, action, and probe-class parity (sharp 1/T softmax amplifies ULP drift).
            self.greedy_parity = len(replay) == len(expected) and all(
                (a.color, a.point, a.token_ids) == (b.color, b.point, b.token_ids)
                and int(torch.tensor(a.logits).argmax()) == int(torch.tensor(b.logits).argmax())
                for a, b in zip(replay, expected, strict=True)
            )
        else:
            self.greedy_parity = replay == expected
        # Capture only the terminal fields. Tracing the trial itself would inflate rollback latency.
        await self.engine.select_trace(TraceSelection(states=True))
        try:
            await self.sequences.aclose()
            trace = await self.engine.trace_snapshot()
            oracle_fields = retired_fields(trace, oracle.route)
            parent_fields = retired_fields(trace, self.parent.route)
            if not self._apc:
                self.state_parity = oracle_fields == parent_fields
            else:
                # Require exact step-counter parity (zero double-writes) and BF16-tolerant EMA parity.
                self.state_parity = oracle_fields.keys() == parent_fields.keys() and all(
                    _fields_match_apc(name, oracle_fields[name], parent_fields[name]) for name in oracle_fields
                )
        finally:
            await self.engine.select_trace(TraceSelection())

    async def close(self) -> None:
        try:
            await self.sequences.aclose()
        finally:
            await self.stack.aclose()
