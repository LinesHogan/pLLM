"""Row roles follow the prompt length; only the final row of a recomputed history is a new decode."""

import pytest

from pllm.contracts.hidden_locator import HiddenPhase
from pllm.contracts.packed_rows import label_rows, tap_selection
from pllm.contracts.request_identity import RequestIdentity


def test_resumed_history_is_generated_but_only_its_final_row_is_new():
    # vLLM resumes a preempted request (prompt 4, three outputs) by recomputing all seven tokens.
    batch = label_rows((RequestIdentity("r", 0, 0),), [7], [4], [0], 0).row_batch
    rows = batch.rows
    assert [row.phase for row in rows] == [HiddenPhase.PREFILL] * 4 + [HiddenPhase.DECODE] * 3
    assert batch.latest_decode_rows == (rows[6],)
    assert [row.prompt_length for row in rows] == [4] * 7
    assert batch.producer_rows(HiddenPhase.PREFILL) == (rows[3],)


@pytest.mark.parametrize("length", [1, 75, 127, 128, 129, 2047, 2048, 2049])
@pytest.mark.parametrize("budget", [1, 127, 128, 129, 512])
def test_prompt_chunks_select_one_completion_among_reordered_decode_rows(length, budget):
    identities = (RequestIdentity("decode", 1, 0), RequestIdentity("prompt", 0, 0))
    endings = []
    for offset in range(0, length, budget):
        count = min(budget, length - offset)
        batch = label_rows(identities, [1, count], [1, length], [10 + offset, offset], offset).row_batch
        endings.extend(batch.producer_rows(HiddenPhase.PREFILL))
        assert batch.producer_rows(HiddenPhase.DECODE) == (batch.rows[0],)
    assert len(endings) == 1 and endings[0].token_offset == length - 1


def test_bulk_labels_links_and_tap_slots_match_retained_replay_and_slot_reuse():
    """Compare all native facts with the prior record semantics as membership and generations change."""
    import numpy as np

    from pllm.contracts.packed_rows import PackedPhaseRow, RowLabeler

    labeler = RowLabeler()
    identities = tuple(RequestIdentity(key, index, 0) for index, key in enumerate(("a", "b", "c")))
    for identity in identities[:2]:
        labeler.admit(identity)
    frontiers = {}
    for step, (members, counts, lengths, done) in enumerate(
        (
            ((0, 1), (2, 1), (4, 1), (0, 0)),
            ((1, 0), (1, 3), (1, 4), (1, 2)),
            ((0,), (3,), (4,), (0,)),  # partial retained replay
            ((0, 1), (3, 1), (4, 1), (3, 2)),  # replay crosses the prompt ending
            ((2, 0), (1, 1), (1, 4), (0, 6)),  # cancelled b's native ID is reused by c
        )
    ):
        if step == 4:
            labeler.retire(identities[1])
            labeler.admit(identities[2])
        active = tuple(identities[index] for index in members)
        ids = np.array([labeler.ids[identity.request_id] for identity in active], dtype=np.int64)
        actual = labeler.prepare(
            *(np.array(values, dtype=np.int32) for values in (counts, lengths, done)), ids, step, True
        )
        rows, links = [], []
        for ordinal, (identity, count, length, start) in enumerate(zip(active, counts, lengths, done, strict=True)):
            for offset in range(start, start + count):
                rows.append(
                    PackedPhaseRow(
                        len(rows),
                        ordinal,
                        offset,
                        HiddenPhase.PREFILL if offset < length else HiddenPhase.DECODE,
                        identity,
                        length,
                        offset < frontiers.get(identity, 0),
                    )
                )
            links.append(len(rows) - 1)
            frontiers[identity] = max(frontiers.get(identity, 0), start + count)
        assert actual.row_batch.rows == tuple(rows) and actual.packed_indices.tolist() == links
        last = {row.request_ordinal: row for row in rows}
        for phases in (
            (HiddenPhase.DECODE,),
            (HiddenPhase.PREFILL,),
            (HiddenPhase.DECODE, HiddenPhase.PREFILL),
            (HiddenPhase.ALL,),
        ):
            kind = tap_selection(phases)
            selected = [
                row.packed_row_index
                for phase in phases
                for row in rows
                if not row.recomputed
                and (
                    phase is HiddenPhase.ALL
                    or row.phase is phase
                    and (
                        row is last[row.request_ordinal]
                        if phase is HiddenPhase.DECODE
                        else row.token_offset == row.prompt_length - 1
                    )
                )
            ]
            np.testing.assert_array_equal(actual.row_batch.tap_selected[kind], selected)
            slots = np.arange(len(selected), dtype=np.int64)[::-1] + step * 7
            expected = np.full(len(rows), slots[0] if slots.size else 0, dtype=np.int64)
            expected[selected] = slots
            mapped = slots[actual.row_batch.tap_ranks[kind]] if slots.size else np.zeros(len(rows), dtype=np.int64)
            np.testing.assert_array_equal(mapped, expected)


def test_zero_token_requests_have_no_sampler_row():
    import numpy as np

    from pllm import _core

    identities = tuple(RequestIdentity(name, i, i) for i, name in enumerate("abcd"))
    batch = label_rows(identities, [0, 2, 0, 1], [2] * 4, [0] * 4, 0)
    rows = batch.row_batch
    assert batch.packed_indices.tolist() == rows.request_indices.tolist() == [1, 2]
    assert batch.identities == (identities[1], identities[3])
    empty = np.empty(0, dtype=np.int64)
    columns, _, _ = _core.row_plan(
        rows.columns,
        np.arange(3),
        batch.packed_indices,
        rows.identity_data,
        rows.identity_offsets,
        empty,
        empty,
        empty,
        True,
    )
    assert columns[0].tolist() == [-1, 0, 1]


def test_native_tables_reject_fortran_and_unaligned_buffers():
    import numpy as np

    from pllm import _core

    empty = np.empty(0, dtype=np.int64)
    ledger = _core.SlotLedger([3, 3])
    for field in (0, 1):
        ledger.allocate(field, 2, empty)
    for matrix in (
        np.asfortranarray([[0, 1], [1, 0]], dtype=np.int64),
        np.ndarray((2, 2), np.int64, buffer=bytearray(33), offset=1),
    ):
        with pytest.raises(ValueError):
            ledger.hold(matrix)
        with pytest.raises(ValueError):
            ledger.release(matrix, 0, empty)
        assert ledger.free_count(0) == ledger.free_count(1) == 1
    cols = np.zeros((5, 2), dtype=np.int64)
    slots = np.empty((0, 0), dtype=np.int64)
    inputs = np.empty((0, 3), dtype=np.int64)
    host = np.full(12, 7, dtype=np.int64)
    for output, columns in (
        (host, np.asfortranarray(cols)),
        (np.ndarray(12, np.int64, buffer=bytearray(97), offset=1), cols),
    ):
        with pytest.raises(ValueError):
            _core.fill_table(output, columns, slots, empty, slots, inputs, 2, 0)
    assert (host == 7).all()
    with pytest.raises(ValueError):
        _core.row_plan(
            np.asfortranarray(np.zeros((7, 2), dtype=np.int64)), empty, empty, empty, empty, empty, empty, empty, False
        )


def test_seeded_prefix_replay_suppresses_updates_and_resets_on_readmission():
    import numpy as np

    from pllm.contracts.packed_rows import RowLabeler

    labeler = RowLabeler()
    identity = RequestIdentity("shadow", 0, 0, "branch")

    def replay(done, count, keep=True):
        ids = np.array([labeler.ids[identity.request_id]], dtype=np.int64)
        scheduled, prompt, computed = (np.array([n], dtype=np.int32) for n in (count, 4, done))
        batch = labeler.prepare(scheduled, prompt, computed, ids, 0, keep).row_batch
        return [row.recomputed for row in batch.rows], batch.tap_selected[tap_selection((HiddenPhase.ALL,))].tolist()

    labeler.admit(identity, frontier=5)
    slot = labeler.ids[identity.request_id]
    assert replay(0, 4) == ([True] * 4, [])
    assert replay(4, 3) == ([True, False, False], [1, 2])
    assert replay(5, 2) == ([True, True], [])
    labeler.retire(identity)
    with pytest.raises(ValueError, match="frontier"):
        labeler.admit(identity, frontier=-1)
    assert not labeler.ids
    labeler.admit(identity, frontier=2)
    assert labeler.ids[identity.request_id] == slot
    assert replay(0, 3, keep=False) == ([False] * 3, [0, 1, 2])
    assert replay(0, 3) == ([True, True, False], [2])
