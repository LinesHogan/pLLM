"""CPU evidence for selective hashes, stock admission, and role sensitivity."""

import inspect
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm import SamplingParams
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.request import Request

import pllm
from pllm.backends.vllm import compat
from pllm.backends.vllm.prefix_cache import CachePolicy, RequestBlockHasher, WorkloadScheduler
from pllm.config import ExecutionOptions
from pllm.workloads.recirculation import RecirculationWorkload
from pllm.workloads.step_loop import StepLoopWorkload
from test.workloads.test_recirculation import FACTS

POLICY = CachePolicy(0, True, "isolate")
HASH = get_hash_fn_by_name("sha256")
init_none_hash(HASH)


def request(prompt, size=4, policy=POLICY, **kwargs):
    result = Request("test", [1] * prompt, policy.sampling(SamplingParams(max_tokens=32)), None, **kwargs)
    result._block_hasher = RequestBlockHasher(size, HASH, policy)
    result.update_block_hashes()
    return result


def media(modality, identifier, offset, length):
    return MultiModalFeatureSpec(
        data=None, modality=modality, identifier=identifier, mm_position=PlaceholderRange(offset, length)
    )


def test_resumed_image_before_audio_matches_one_shot_and_distinguishes_images():
    def resume(image):
        features = [media("image", image, 5, 5), media("audio", "sound", 10, 4)]
        incoming = request(16, mm_features=features)
        expected = incoming.block_hashes.copy()
        for blocks in (1, 2, 3):
            del incoming.block_hashes[blocks:]
            incoming.update_block_hashes()
            assert incoming.block_hashes == expected
        return incoming.block_hashes

    left, right = resume("first"), resume("second")
    assert left[0] == right[0]
    assert all(a != b for a, b in zip(left[1:], right[1:], strict=True))


def test_overlapping_media_cannot_supply_complete_prefix_keys():
    with pytest.raises(ValueError, match="non-overlapping media spans or disable prefix caching"):
        request(16, mm_features=[media("video", "clip", 2, 12), media("audio", "sound", 3, 5)])


@pytest.mark.parametrize("size", (2, 4, 8))
@pytest.mark.parametrize("boundary", (0, 3, 4, 5, 8))
def test_boundaries_and_incremental_resume(size, boundary):
    donor, receiver = request(boundary, size), request(16, size)
    donor.append_output_token_ids([1] * (16 - boundary))
    for index, (left, right) in enumerate(zip(donor.block_hashes, receiver.block_hashes, strict=True)):
        assert (left == right) == ((index + 1) * size <= boundary)
    expected = list(donor.block_hashes)
    donor.block_hashes.clear()
    donor.update_block_hashes()
    assert donor.block_hashes == expected
    donor.update_block_hashes()
    assert donor.block_hashes == expected


@pytest.mark.parametrize("policy", (replace(POLICY, generated_kv="reuse"), replace(POLICY, role_sensitive=False)))
def test_reuse_and_stateless_routes(policy):
    donor, receiver = request(3, policy=policy), request(16, policy=policy)
    donor.append_output_token_ids([1] * 13)
    assert donor.block_hashes == receiver.block_hashes


@pytest.mark.parametrize("enabled,offload", ((True, True), (False, False), (False, True)))
def test_admission_rehashes_before_connector(enabled, offload):
    scheduler = object.__new__(WorkloadScheduler)
    scheduler.hash_block_size, scheduler.cache_config = (
        4,
        SimpleNamespace(prefix_caching_hash_algo="sha256", enable_prefix_caching=enabled),
    )
    # vLLM 0.32 reads spec_decode_metrics_level; 0.34 also reads scheduler_config.max_num_inflight_kv_loads.
    scheduler.requests, scheduler.waiting, scheduler.log_stats, scheduler.spec_decode_metrics_level = (
        {},
        FCFSRequestQueue(),
        False,
        "none",
    )
    scheduler.scheduler_config = SimpleNamespace(max_num_inflight_kv_loads=0, max_async_kv_loads_per_step=0)
    scheduler.collect_stats = False
    scheduler.ec_connector = None
    scheduler.connector = Mock() if offload else None
    incoming = Request(
        "test",
        [1] * 8,
        POLICY.sampling(SamplingParams(max_tokens=8)),
        None,
        block_hasher=get_request_block_hasher(4, HASH) if enabled else None,
    )
    stock = list(incoming.block_hashes)

    def admitted(req):
        assert req.block_hashes != stock

    if offload:
        scheduler.connector.on_new_request.side_effect = admitted
    scheduler.add_request(incoming)
    assert incoming.block_hashes == (request(8).block_hashes if enabled or offload else [])
    assert scheduler.requests["test"] is incoming and scheduler.waiting.peek_request() is incoming
    if offload:
        scheduler.connector.on_new_request.assert_called_once_with(incoming)


def test_scheduler_forwards_stats_keyword(monkeypatch):
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler

    init = Mock(return_value=None)
    monkeypatch.setattr(AsyncScheduler, "__init__", init)
    stats = {"collect_stats" if compat.VLLM_035 else "log_stats": True}
    WorkloadScheduler(Mock(), Mock(), Mock(), 64, **stats)

    bound = inspect.signature(Scheduler.__init__).bind(None, *init.call_args.args, **init.call_args.kwargs)
    assert bound.arguments.items() >= stats.items()


def test_streaming_prompt_hash_uses_appended_chunk_before_count_refresh():
    incoming = request(3)
    incoming.prompt_token_ids.extend([1] * 5)
    incoming._all_token_ids.extend([1] * 5)
    incoming.update_block_hashes()
    assert incoming.block_hashes == request(8).block_hashes
    incoming.num_prompt_tokens = 8
    incoming.append_output_token_ids([1] * 4)
    assert incoming.block_hashes[-1] != request(12).block_hashes[-1]


def test_namespace_caller_extras_and_envelope():
    params = SamplingParams(extra_args={"caller": 17})
    assert POLICY.sampling(params).extra_args["caller"] == 17 and params.extra_args == {"caller": 17}
    assert CachePolicy.read(POLICY.sampling(params)) == POLICY
    baseline = request(8).block_hashes
    assert request(8, cache_salt="caller").block_hashes != baseline
    assert request(8, policy=replace(POLICY, namespace="b" * 64)).block_hashes != baseline
    assert request(8, policy=replace(POLICY, generated_kv="reuse")).block_hashes != baseline
    with pytest.raises(ValueError, match="workload handle"):
        CachePolicy.read(SamplingParams())


class GeneratedRoute(pllm.Workload):
    @pllm.custom_forward(tokens="all")
    def loop(self, layers):
        return layers(hidden=torch.where(layers.generated, layers.embeddings * 0.5, layers.embeddings))[-1]


class DecodeRoute(pllm.Workload):
    @pllm.custom_forward(tokens="decode")
    def loop(self, layers):
        return layers(hidden=layers.embeddings * 0.5)[-1]


@pytest.mark.parametrize(
    "workload,sensitive",
    ((StepLoopWorkload(), True), (RecirculationWorkload(), False), (GeneratedRoute(), True), (DecodeRoute(), True)),
)
def test_role_sensitivity(workload, sensitive):
    facts = replace(FACTS, probe=replace(FACTS.probe, position_states=workload.backend_requirements().position_states))
    attachment = workload.compile_backend(facts, ExecutionOptions()).attachment
    assert CachePolicy.for_attachment(attachment, "isolate", 0).role_sensitive is sensitive


@pytest.mark.parametrize("active", ("step", "admitted", "_pending"))
def test_active_replacement_rejected(active):
    from pllm.execution.step_driver import StepDriver

    with pytest.raises(RuntimeError, match="finish or abort"):
        StepDriver.require_idle(
            SimpleNamespace(**{name: (True if name == active else None) for name in ("step", "admitted", "_pending")})
        )


def test_offload_rejects_state_dependent_prefix_without_local_cache():
    from pllm.backends.vllm.admission import admit_workload
    from pllm.execution.compile_facts import BackendRequirements

    requirements = BackendRequirements(prefix_cache_unsafe_reason="prompt KV depends on request state")
    config = pllm.ModelConfig("local", enable_prefix_caching=False)
    admit_workload(config, requirements)
    with pytest.raises(ValueError, match="prompt KV depends on request state"):
        admit_workload(replace(config, kv_offload=pllm.KVOffload()), requirements)
