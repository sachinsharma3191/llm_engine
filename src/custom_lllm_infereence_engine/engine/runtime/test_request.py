"""100% statement + branch coverage for engine.runtime.request.

Run:
    pytest -q src/engine/runtime/test_request.py
    pytest -q --cov=engine.runtime.request --cov-branch --cov-report=term-missing
"""

import re
from dataclasses import FrozenInstanceError, fields
from itertools import product
from uuid import UUID

import pytest

from custom_lllm_infereence_engine.engine.runtime import request as mod
from custom_lllm_infereence_engine.engine.runtime.request import (
    InferenceRequest,
    RequestState,
    RequestStatus,
    SamplingParams,
    allowed_transitions,
)

ALL_STATUSES = tuple(RequestStatus)
TERMINAL = frozenset(
    {RequestStatus.COMPLETED, RequestStatus.FAILED, RequestStatus.CANCELLED}
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class FakeClock:
    """Deterministic stand-in for time.perf_counter."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def tick(self, delta: float = 1.0) -> float:
        self.now += delta
        return self.now


@pytest.fixture
def clock(monkeypatch):
    """Patch the module-global perf_counter used by the methods.

    NOTE: this does *not* affect InferenceRequest.arrival_time, because
    `field(default_factory=perf_counter)` captured the real function object
    at class-creation time. Tests therefore pass arrival_time explicitly.
    """
    c = FakeClock()
    monkeypatch.setattr(mod, "perf_counter", c)
    return c


def make_request(arrival_time: float = 100.0, **kwargs) -> InferenceRequest:
    kwargs.setdefault("prompt", "hello")
    return InferenceRequest(arrival_time=arrival_time, **kwargs)


def make_state(
    status: RequestStatus = RequestStatus.WAITING, arrival_time: float = 100.0
) -> RequestState:
    state = RequestState(request=make_request(arrival_time=arrival_time))
    state.status = status  # bypass the FSM on purpose, for unit isolation
    return state


# ---------------------------------------------------------------------------
# RequestStatus
# ---------------------------------------------------------------------------


class TestRequestStatus:

    def test_is_a_str_enum(self):
        assert issubclass(RequestStatus, str)
        assert RequestStatus.WAITING == "waiting"
        assert "waiting" == RequestStatus.WAITING

    @pytest.mark.parametrize(
        "member, value",
        [
            (RequestStatus.WAITING, "waiting"),
            (RequestStatus.PREFILLING, "prefilling"),
            (RequestStatus.DECODING, "decoding"),
            (RequestStatus.PREEMPTED, "preempted"),
            (RequestStatus.COMPLETED, "completed"),
            (RequestStatus.FAILED, "failed"),
            (RequestStatus.CANCELLED, "cancelled"),
        ],
    )
    def test_member_values(self, member, value):
        assert member.value == value
        assert RequestStatus(value) is member

    def test_exhaustive_membership(self):
        assert len(ALL_STATUSES) == 7
        assert {s.value for s in ALL_STATUSES} == {
            "waiting",
            "prefilling",
            "decoding",
            "preempted",
            "completed",
            "failed",
            "cancelled",
        }

    def test_unknown_value_rejected(self):
        with pytest.raises(ValueError):
            RequestStatus("retired")


# ---------------------------------------------------------------------------
# SamplingParams
# ---------------------------------------------------------------------------


class TestSamplingParams:

    def test_defaults(self):
        p = SamplingParams()
        assert p.temperature == 1.0
        assert p.top_k == 0
        assert p.top_p == 1.0
        assert p.max_new_tokens == 128

    def test_overrides(self):
        p = SamplingParams(temperature=0.0, top_k=50, top_p=0.9, max_new_tokens=1)
        assert (p.temperature, p.top_k, p.top_p, p.max_new_tokens) == (0.0, 50, 0.9, 1)

    def test_positional_field_order(self):
        assert [f.name for f in fields(SamplingParams)] == [
            "temperature",
            "top_k",
            "top_p",
            "max_new_tokens",
        ]
        assert SamplingParams(0.5, 2, 0.8, 7) == SamplingParams(
            temperature=0.5, top_k=2, top_p=0.8, max_new_tokens=7
        )

    def test_frozen(self):
        p = SamplingParams()
        with pytest.raises(FrozenInstanceError):
            p.temperature = 0.5

    def test_value_equality_and_hashable(self):
        assert SamplingParams() == SamplingParams()
        assert SamplingParams(temperature=0.5) != SamplingParams()
        assert len({SamplingParams(), SamplingParams()}) == 1

    def test_no_shared_mutable_state_between_requests(self):
        a, b = InferenceRequest(prompt="a"), InferenceRequest(prompt="b")
        assert a.sampling_params == b.sampling_params
        assert a.sampling_params is not b.sampling_params


# ---------------------------------------------------------------------------
# InferenceRequest
# ---------------------------------------------------------------------------


class TestInferenceRequest:

    def test_prompt_is_required(self):
        with pytest.raises(TypeError):
            InferenceRequest()

    def test_defaults_are_generated(self):
        r = InferenceRequest(prompt="hi")
        assert r.prompt == "hi"
        assert r.sampling_params == SamplingParams()
        assert isinstance(r.request_id, str)
        assert isinstance(r.arrival_time, float)

    def test_request_id_is_a_uuid4_string(self):
        r = InferenceRequest(prompt="hi")
        parsed = UUID(r.request_id)
        assert str(parsed) == r.request_id
        assert parsed.version == 4

    def test_request_ids_are_unique(self):
        ids = {InferenceRequest(prompt="hi").request_id for _ in range(100)}
        assert len(ids) == 100

    def test_arrival_time_uses_monotonic_clock(self):
        first = InferenceRequest(prompt="a").arrival_time
        second = InferenceRequest(prompt="b").arrival_time
        assert second >= first

    def test_explicit_values_override_factories(self):
        params = SamplingParams(top_k=4)
        r = InferenceRequest(
            prompt="p",
            sampling_params=params,
            request_id="fixed-id",
            arrival_time=42.5,
        )
        assert r.sampling_params is params
        assert r.request_id == "fixed-id"
        assert r.arrival_time == 42.5

    def test_frozen(self):
        r = InferenceRequest(prompt="hi")
        with pytest.raises(FrozenInstanceError):
            r.prompt = "bye"
        with pytest.raises(FrozenInstanceError):
            r.request_id = "x"

    def test_equality_ignores_nothing(self):
        a = InferenceRequest(prompt="p", request_id="i", arrival_time=1.0)
        b = InferenceRequest(prompt="p", request_id="i", arrival_time=1.0)
        c = InferenceRequest(prompt="p", request_id="j", arrival_time=1.0)
        assert a == b and a != c


# ---------------------------------------------------------------------------
# allowed_transitions table
# ---------------------------------------------------------------------------


class TestAllowedTransitionsTable:

    def test_only_non_terminal_states_have_outgoing_edges(self):
        assert set(allowed_transitions) == set(ALL_STATUSES) - TERMINAL

    def test_table_contents(self):
        assert allowed_transitions == {
            RequestStatus.WAITING: {
                RequestStatus.PREFILLING,
                RequestStatus.FAILED,
                RequestStatus.CANCELLED,
            },
            RequestStatus.PREFILLING: {
                RequestStatus.DECODING,
                RequestStatus.COMPLETED,
                RequestStatus.PREEMPTED,
                RequestStatus.FAILED,
                RequestStatus.CANCELLED,
            },
            RequestStatus.DECODING: {
                RequestStatus.PREEMPTED,
                RequestStatus.COMPLETED,
                RequestStatus.FAILED,
                RequestStatus.CANCELLED,
            },
            RequestStatus.PREEMPTED: {
                RequestStatus.WAITING,
                RequestStatus.FAILED,
                RequestStatus.CANCELLED,
            },
        }

    def test_every_non_terminal_state_can_fail_and_cancel(self):
        for targets in allowed_transitions.values():
            assert RequestStatus.FAILED in targets
            assert RequestStatus.CANCELLED in targets

    def test_no_self_loops(self):
        for src, targets in allowed_transitions.items():
            assert src not in targets


# ---------------------------------------------------------------------------
# RequestState construction
# ---------------------------------------------------------------------------


class TestRequestStateDefaults:

    def test_request_is_required(self):
        with pytest.raises(TypeError):
            RequestState()

    def test_default_field_values(self):
        req = make_request()
        s = RequestState(request=req)
        assert s.request is req
        assert s.status is RequestStatus.WAITING
        assert s.prompt_token_ids == []
        assert s.generated_token_ids == []
        assert s.scheduled_timestamp is None
        assert s.prefill_start_time is None
        assert s.prefill_end_time is None
        assert s.first_token_time is None
        assert s.token_timestamps == []
        assert s.completion_time is None
        assert s.error is None

    def test_mutable_defaults_are_not_shared(self):
        a = RequestState(request=make_request())
        b = RequestState(request=make_request())
        a.prompt_token_ids.append(1)
        a.generated_token_ids.append(2)
        a.token_timestamps.append(3.0)
        assert b.prompt_token_ids == []
        assert b.generated_token_ids == []
        assert b.token_timestamps == []

    def test_state_is_mutable(self):
        s = RequestState(request=make_request())
        s.scheduled_timestamp = 1.0
        s.prefill_start_time = 2.0
        s.prefill_end_time = 3.0
        assert (s.scheduled_timestamp, s.prefill_start_time, s.prefill_end_time) == (
            1.0,
            2.0,
            3.0,
        )

    def test_classvars_are_not_dataclass_fields(self):
        names = {f.name for f in fields(RequestState)}
        assert "terminal_states" not in names
        assert "valid_append_token_states" not in names

    def test_terminal_states_classvar(self):
        assert RequestState.terminal_states == TERMINAL
        assert isinstance(RequestState.terminal_states, frozenset)

    def test_valid_append_token_states_classvar(self):
        assert RequestState.valid_append_token_states == frozenset(
            {RequestStatus.DECODING, RequestStatus.PREFILLING}
        )
        assert isinstance(RequestState.valid_append_token_states, frozenset)

    def test_classvars_shared_by_instances(self):
        a, b = make_state(), make_state()
        assert a.terminal_states is b.terminal_states
        assert a.valid_append_token_states is b.valid_append_token_states


# ---------------------------------------------------------------------------
# is_terminal
# ---------------------------------------------------------------------------


class TestIsTerminal:

    @pytest.mark.parametrize("status", sorted(TERMINAL, key=lambda s: s.value))
    def test_terminal_statuses(self, status):
        assert make_state(status).is_terminal() is True

    @pytest.mark.parametrize(
        "status", sorted(set(ALL_STATUSES) - TERMINAL, key=lambda s: s.value)
    )
    def test_non_terminal_statuses(self, status):
        assert make_state(status).is_terminal() is False


# ---------------------------------------------------------------------------
# transition_to
# ---------------------------------------------------------------------------


class TestTransitionTo:

    @pytest.mark.parametrize(
        "src, dst",
        [(src, dst) for src, targets in allowed_transitions.items() for dst in targets],
    )
    def test_all_legal_edges(self, src, dst, clock):
        s = make_state(src)
        s.transition_to(dst)
        assert s.status is dst

    @pytest.mark.parametrize(
        "src, dst",
        [
            (src, dst)
            for src, dst in product(ALL_STATUSES, ALL_STATUSES)
            if src not in TERMINAL and dst not in allowed_transitions[src]
        ],
    )
    def test_all_illegal_edges_from_live_states(self, src, dst, clock):
        s = make_state(src)
        with pytest.raises(ValueError, match="Invalid transition"):
            s.transition_to(dst)
        assert s.status is src
        assert s.completion_time is None

    @pytest.mark.parametrize(
        "src, dst",
        [
            (src, dst)
            for src, dst in product(
                sorted(TERMINAL, key=lambda s: s.value), ALL_STATUSES
            )
        ],
    )
    def test_no_edges_leave_a_terminal_state(self, src, dst, clock):
        s = make_state(src)
        with pytest.raises(ValueError, match="Cannot transition from terminal state"):
            s.transition_to(dst)
        assert s.status is src

    def test_terminal_check_precedes_table_lookup(self, clock):
        """A terminal source must raise the terminal error, not 'Invalid transition'."""
        s = make_state(RequestStatus.COMPLETED)
        with pytest.raises(ValueError) as exc:
            s.transition_to(RequestStatus.COMPLETED)
        assert "terminal state" in str(exc.value)
        assert "Invalid transition" not in str(exc.value)

    def test_error_message_names_both_states(self, clock):
        s = make_state(RequestStatus.WAITING)
        with pytest.raises(ValueError) as exc:
            s.transition_to(RequestStatus.DECODING)
        msg = str(exc.value)
        assert re.search(r"WAITING|waiting", msg)
        assert re.search(r"DECODING|decoding", msg)

    def test_missing_table_entry_is_treated_as_no_legal_targets(
        self, monkeypatch, clock
    ):
        """Covers the `allowed_transitions.get(self.status, set())` fallback,
        which is unreachable while the table covers every non-terminal state."""
        monkeypatch.delitem(mod.allowed_transitions, RequestStatus.WAITING)
        s = make_state(RequestStatus.WAITING)
        with pytest.raises(ValueError, match="Invalid transition"):
            s.transition_to(RequestStatus.PREFILLING)
        assert s.status is RequestStatus.WAITING

    def test_non_terminal_transition_leaves_completion_time_unset(self, clock):
        s = make_state(RequestStatus.WAITING)
        s.transition_to(RequestStatus.PREFILLING)
        s.transition_to(RequestStatus.DECODING)
        assert s.completion_time is None

    @pytest.mark.parametrize("terminal", sorted(TERMINAL, key=lambda s: s.value))
    def test_entering_terminal_state_stamps_completion_time(self, terminal, clock):
        s = make_state(RequestStatus.PREFILLING)
        clock.now = 1234.5
        s.transition_to(terminal)
        assert s.status is terminal
        assert s.completion_time == 1234.5

    def test_full_happy_path_lifecycle(self, clock):
        s = make_state(RequestStatus.WAITING)
        s.transition_to(RequestStatus.PREFILLING)
        s.transition_to(RequestStatus.DECODING)
        s.transition_to(RequestStatus.COMPLETED)
        assert s.is_terminal()

    def test_preemption_requeue_cycle(self, clock):
        s = make_state(RequestStatus.WAITING)
        for _ in range(3):
            s.transition_to(RequestStatus.PREFILLING)
            s.transition_to(RequestStatus.DECODING)
            s.transition_to(RequestStatus.PREEMPTED)
            s.transition_to(RequestStatus.WAITING)
        assert s.status is RequestStatus.WAITING
        assert s.completion_time is None

    def test_prefill_can_complete_without_decoding(self, clock):
        s = make_state(RequestStatus.PREFILLING)
        s.transition_to(RequestStatus.COMPLETED)
        assert s.status is RequestStatus.COMPLETED

    def test_preempted_cannot_jump_straight_to_decoding(self, clock):
        s = make_state(RequestStatus.PREEMPTED)
        with pytest.raises(ValueError, match="Invalid transition"):
            s.transition_to(RequestStatus.DECODING)

    def test_transition_returns_none(self, clock):
        s = make_state(RequestStatus.WAITING)
        assert s.transition_to(RequestStatus.PREFILLING) is None


# ---------------------------------------------------------------------------
# append_token
# ---------------------------------------------------------------------------


class TestAppendToken:

    @pytest.mark.parametrize(
        "status", [RequestStatus.PREFILLING, RequestStatus.DECODING]
    )
    def test_appends_in_valid_states(self, status, clock):
        s = make_state(status)
        clock.now = 10.0
        s.append_token(7)
        assert s.generated_token_ids == [7]
        assert s.token_timestamps == [10.0]

    @pytest.mark.parametrize(
        "status",
        sorted(
            set(ALL_STATUSES) - {RequestStatus.PREFILLING, RequestStatus.DECODING},
            key=lambda s: s.value,
        ),
    )
    def test_rejects_invalid_states(self, status, clock):
        s = make_state(status)
        with pytest.raises(ValueError, match="Cannot append token in state"):
            s.append_token(1)
        assert s.generated_token_ids == []
        assert s.token_timestamps == []
        assert s.first_token_time is None

    def test_first_token_time_set_on_first_append(self, clock):
        s = make_state(RequestStatus.DECODING)
        clock.now = 20.0
        s.append_token(1)
        assert s.first_token_time == 20.0

    def test_first_token_time_not_overwritten(self, clock):
        s = make_state(RequestStatus.DECODING)
        clock.now = 20.0
        s.append_token(1)
        clock.tick(5.0)
        s.append_token(2)
        clock.tick(5.0)
        s.append_token(3)
        assert s.first_token_time == 20.0
        assert s.token_timestamps == [20.0, 25.0, 30.0]
        assert s.generated_token_ids == [1, 2, 3]

    def test_timestamp_and_token_lists_stay_aligned(self, clock):
        s = make_state(RequestStatus.DECODING)
        for i in range(10):
            clock.tick()
            s.append_token(i)
        assert len(s.generated_token_ids) == len(s.token_timestamps) == 10

    def test_one_timestamp_per_append_call(self, clock):
        """perf_counter is read once per token, not once per list."""
        s = make_state(RequestStatus.DECODING)
        clock.now = 5.0
        s.append_token(1)
        assert s.token_timestamps[0] == s.first_token_time == 5.0

    def test_duplicate_and_zero_token_ids_allowed(self, clock):
        s = make_state(RequestStatus.DECODING)
        s.append_token(0)
        s.append_token(0)
        s.append_token(-1)
        assert s.generated_token_ids == [0, 0, -1]

    def test_prefill_then_decode_accumulates(self, clock):
        s = make_state(RequestStatus.PREFILLING)
        s.append_token(1)
        s.transition_to(RequestStatus.DECODING)
        s.append_token(2)
        assert s.generated_token_ids == [1, 2]

    def test_append_returns_none(self, clock):
        s = make_state(RequestStatus.DECODING)
        assert s.append_token(1) is None

    def test_prompt_token_ids_untouched(self, clock):
        s = make_state(RequestStatus.DECODING)
        s.prompt_token_ids.extend([9, 9, 9])
        s.append_token(1)
        assert s.prompt_token_ids == [9, 9, 9]


# ---------------------------------------------------------------------------
# mark_completed / mark_failed / cancel
# ---------------------------------------------------------------------------


class TestMarkCompleted:

    def test_from_decoding(self, clock):
        s = make_state(RequestStatus.DECODING)
        clock.now = 50.0
        s.mark_completed()
        assert s.status is RequestStatus.COMPLETED
        assert s.completion_time == 50.0
        assert s.error is None

    def test_from_prefilling(self, clock):
        s = make_state(RequestStatus.PREFILLING)
        s.mark_completed()
        assert s.status is RequestStatus.COMPLETED

    @pytest.mark.parametrize("status", [RequestStatus.WAITING, RequestStatus.PREEMPTED])
    def test_illegal_sources(self, status, clock):
        s = make_state(status)
        with pytest.raises(ValueError, match="Invalid transition"):
            s.mark_completed()
        assert s.status is status

    def test_double_complete_raises(self, clock):
        s = make_state(RequestStatus.DECODING)
        s.mark_completed()
        with pytest.raises(ValueError, match="terminal state"):
            s.mark_completed()


class TestMarkFailed:

    @pytest.mark.parametrize(
        "status", sorted(allowed_transitions, key=lambda s: s.value)
    )
    def test_from_every_live_state(self, status, clock):
        s = make_state(status)
        clock.now = 77.0
        s.mark_failed("boom")
        assert s.status is RequestStatus.FAILED
        assert s.error == "boom"
        assert s.completion_time == 77.0

    def test_empty_error_string_preserved(self, clock):
        s = make_state(RequestStatus.DECODING)
        s.mark_failed("")
        assert s.error == ""

    def test_error_is_required(self, clock):
        s = make_state(RequestStatus.DECODING)
        with pytest.raises(TypeError):
            s.mark_failed()

    def test_error_not_recorded_when_transition_rejected(self, clock):
        s = make_state(RequestStatus.COMPLETED)
        with pytest.raises(ValueError, match="terminal state"):
            s.mark_failed("late")
        assert s.error is None
        assert s.status is RequestStatus.COMPLETED

    def test_cannot_fail_after_completion(self, clock):
        s = make_state(RequestStatus.DECODING)
        s.mark_completed()
        first_completion = s.completion_time
        with pytest.raises(ValueError, match="terminal state"):
            s.mark_failed("too late")
        assert s.completion_time == first_completion


class TestCancel:

    @pytest.mark.parametrize(
        "status", sorted(allowed_transitions, key=lambda s: s.value)
    )
    def test_from_every_live_state(self, status, clock):
        s = make_state(status)
        clock.now = 88.0
        s.cancel()
        assert s.status is RequestStatus.CANCELLED
        assert s.completion_time == 88.0

    @pytest.mark.parametrize("status", sorted(TERMINAL, key=lambda s: s.value))
    def test_is_a_noop_when_already_terminal(self, status, clock):
        s = make_state(status)
        s.completion_time = 1.0
        assert s.cancel() is None
        assert s.status is status
        assert s.completion_time == 1.0

    def test_is_idempotent(self, clock):
        s = make_state(RequestStatus.WAITING)
        clock.now = 5.0
        s.cancel()
        clock.now = 99.0
        s.cancel()
        s.cancel()
        assert s.status is RequestStatus.CANCELLED
        assert s.completion_time == 5.0

    def test_does_not_clobber_recorded_error(self, clock):
        s = make_state(RequestStatus.DECODING)
        s.mark_failed("oom")
        s.cancel()
        assert s.status is RequestStatus.FAILED
        assert s.error == "oom"

    def test_returns_none_on_success(self, clock):
        s = make_state(RequestStatus.WAITING)
        assert s.cancel() is None


# ---------------------------------------------------------------------------
# get_ttft
# ---------------------------------------------------------------------------


class TestGetTTFT:

    def test_none_before_first_token(self):
        assert make_state().get_ttft() is None

    def test_measured_from_arrival(self, clock):
        s = make_state(RequestStatus.DECODING, arrival_time=100.0)
        clock.now = 100.25
        s.append_token(1)
        assert s.get_ttft() == pytest.approx(0.25)

    def test_unaffected_by_later_tokens(self, clock):
        s = make_state(RequestStatus.DECODING, arrival_time=100.0)
        clock.now = 101.0
        s.append_token(1)
        clock.tick(10.0)
        s.append_token(2)
        assert s.get_ttft() == pytest.approx(1.0)

    def test_zero_when_token_arrives_at_arrival_time(self, clock):
        s = make_state(RequestStatus.PREFILLING, arrival_time=100.0)
        clock.now = 100.0
        s.append_token(1)
        assert s.get_ttft() == 0.0

    def test_includes_queue_wait(self, clock):
        s = make_state(RequestStatus.WAITING, arrival_time=0.0)
        clock.now = 30.0
        s.transition_to(RequestStatus.PREFILLING)
        clock.now = 42.0
        s.append_token(1)
        assert s.get_ttft() == pytest.approx(42.0)


# ---------------------------------------------------------------------------
# get_tpot
# ---------------------------------------------------------------------------


class TestGetTPOT:

    def test_none_with_no_tokens(self):
        assert make_state().get_tpot() is None

    def test_none_with_one_token(self, clock):
        s = make_state(RequestStatus.DECODING)
        s.append_token(1)
        assert s.get_tpot() is None

    def test_two_tokens_is_the_single_gap(self, clock):
        s = make_state(RequestStatus.DECODING)
        clock.now = 0.0
        s.append_token(1)
        clock.now = 2.0
        s.append_token(2)
        assert s.get_tpot() == pytest.approx(2.0)

    def test_mean_over_uniform_gaps(self, clock):
        s = make_state(RequestStatus.DECODING)
        clock.now = 0.0
        s.append_token(0)
        for _ in range(4):
            clock.tick(0.5)
            s.append_token(1)
        assert len(s.token_timestamps) == 5
        assert s.get_tpot() == pytest.approx(0.5)

    def test_mean_over_uneven_gaps_uses_endpoints(self, clock):
        s = make_state(RequestStatus.DECODING)
        s.token_timestamps = [0.0, 10.0, 11.0, 12.0]
        assert s.get_tpot() == pytest.approx(4.0)

    def test_ignores_intermediate_jitter(self, clock):
        a = make_state(RequestStatus.DECODING)
        b = make_state(RequestStatus.DECODING)
        a.token_timestamps = [0.0, 1.0, 2.0, 3.0]
        b.token_timestamps = [0.0, 0.1, 2.9, 3.0]
        assert a.get_tpot() == b.get_tpot() == pytest.approx(1.0)

    def test_zero_when_all_timestamps_identical(self):
        s = make_state(RequestStatus.DECODING)
        s.token_timestamps = [7.0, 7.0, 7.0]
        assert s.get_tpot() == 0.0

    def test_works_on_terminal_state(self, clock):
        s = make_state(RequestStatus.DECODING)
        clock.now = 0.0
        s.append_token(1)
        clock.now = 1.0
        s.append_token(2)
        s.mark_completed()
        assert s.get_tpot() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# get_itl
# ---------------------------------------------------------------------------


class TestGetITL:

    def test_empty_with_no_tokens(self):
        assert make_state().get_itl() == []

    def test_empty_with_one_token(self, clock):
        s = make_state(RequestStatus.DECODING)
        s.append_token(1)
        assert s.get_itl() == []

    def test_one_gap_for_two_tokens(self):
        s = make_state(RequestStatus.DECODING)
        s.token_timestamps = [1.0, 1.5]
        assert s.get_itl() == pytest.approx([0.5])

    def test_n_minus_one_gaps(self):
        s = make_state(RequestStatus.DECODING)
        s.token_timestamps = [0.0, 1.0, 3.0, 6.0, 10.0]
        itl = s.get_itl()
        assert len(itl) == len(s.token_timestamps) - 1
        assert itl == pytest.approx([1.0, 2.0, 3.0, 4.0])

    def test_zero_gaps_allowed(self):
        s = make_state(RequestStatus.DECODING)
        s.token_timestamps = [2.0, 2.0, 2.0]
        assert s.get_itl() == [0.0, 0.0]

    def test_returns_a_fresh_list_each_call(self):
        s = make_state(RequestStatus.DECODING)
        s.token_timestamps = [0.0, 1.0]
        first = s.get_itl()
        first.append(99.0)
        assert s.get_itl() == pytest.approx([1.0])

    def test_mean_of_itl_matches_tpot(self, clock):
        s = make_state(RequestStatus.DECODING)
        s.token_timestamps = [0.0, 0.3, 1.1, 2.0, 5.0]
        itl = s.get_itl()
        assert sum(itl) / len(itl) == pytest.approx(s.get_tpot())

    def test_real_clock_integration(self, clock):
        s = make_state(RequestStatus.DECODING)
        clock.now = 0.0
        s.append_token(1)
        clock.tick(0.25)
        s.append_token(2)
        clock.tick(0.75)
        s.append_token(3)
        assert s.get_itl() == pytest.approx([0.25, 0.75])


# ---------------------------------------------------------------------------
# get_e2e_latency
# ---------------------------------------------------------------------------


class TestGetE2ELatency:

    @pytest.mark.parametrize(
        "status", sorted(set(ALL_STATUSES) - TERMINAL, key=lambda s: s.value)
    )
    def test_none_while_in_flight(self, status):
        assert make_state(status).get_e2e_latency() is None

    @pytest.mark.parametrize("status", sorted(TERMINAL, key=lambda s: s.value))
    def test_none_when_terminal_without_completion_time(self, status):
        """Unreachable via transition_to, which always stamps completion_time;
        guards against a future caller setting `status` directly."""
        s = make_state(status)
        assert s.completion_time is None
        assert s.get_e2e_latency() is None

    def test_completed_latency(self, clock):
        s = make_state(RequestStatus.DECODING, arrival_time=100.0)
        clock.now = 103.5
        s.mark_completed()
        assert s.get_e2e_latency() == pytest.approx(3.5)

    def test_failed_latency(self, clock):
        s = make_state(RequestStatus.WAITING, arrival_time=10.0)
        clock.now = 12.0
        s.mark_failed("nope")
        assert s.get_e2e_latency() == pytest.approx(2.0)

    def test_cancelled_latency(self, clock):
        s = make_state(RequestStatus.PREEMPTED, arrival_time=10.0)
        clock.now = 10.75
        s.cancel()
        assert s.get_e2e_latency() == pytest.approx(0.75)

    def test_zero_latency(self, clock):
        s = make_state(RequestStatus.DECODING, arrival_time=5.0)
        clock.now = 5.0
        s.mark_completed()
        assert s.get_e2e_latency() == 0.0

    def test_latency_is_stable_after_completion(self, clock):
        s = make_state(RequestStatus.DECODING, arrival_time=0.0)
        clock.now = 4.0
        s.mark_completed()
        clock.now = 1000.0
        assert s.get_e2e_latency() == pytest.approx(4.0)

    def test_e2e_is_at_least_ttft(self, clock):
        s = make_state(RequestStatus.PREFILLING, arrival_time=0.0)
        clock.now = 1.0
        s.append_token(1)
        clock.now = 3.0
        s.mark_completed()
        assert s.get_e2e_latency() >= s.get_ttft()


# ---------------------------------------------------------------------------
# End-to-end scenarios
# ---------------------------------------------------------------------------


class TestScenarios:

    def test_full_successful_request(self, clock):
        req = make_request(
            arrival_time=0.0,
            sampling_params=SamplingParams(temperature=0.7, max_new_tokens=4),
        )
        s = RequestState(request=req)
        s.prompt_token_ids = [1, 2, 3]

        clock.now = 1.0
        s.scheduled_timestamp = clock.now
        s.transition_to(RequestStatus.PREFILLING)
        s.prefill_start_time = clock.now

        clock.now = 2.0
        s.prefill_end_time = clock.now
        s.append_token(10)
        s.transition_to(RequestStatus.DECODING)

        for token in (11, 12, 13):
            clock.tick(1.0)
            s.append_token(token)

        s.mark_completed()

        assert s.status is RequestStatus.COMPLETED
        assert s.is_terminal()
        assert s.generated_token_ids == [10, 11, 12, 13]
        assert s.error is None
        assert s.get_ttft() == pytest.approx(2.0)
        assert s.get_itl() == pytest.approx([1.0, 1.0, 1.0])
        assert s.get_tpot() == pytest.approx(1.0)
        assert s.get_e2e_latency() == pytest.approx(5.0)
        assert s.completion_time == 5.0

    def test_preempted_then_resumed_and_completed(self, clock):
        s = make_state(RequestStatus.WAITING, arrival_time=0.0)
        clock.now = 1.0
        s.transition_to(RequestStatus.PREFILLING)
        s.transition_to(RequestStatus.DECODING)
        s.append_token(1)

        s.transition_to(RequestStatus.PREEMPTED)
        with pytest.raises(ValueError, match="Cannot append token in state"):
            s.append_token(2)

        s.transition_to(RequestStatus.WAITING)
        clock.now = 9.0
        s.transition_to(RequestStatus.PREFILLING)
        s.transition_to(RequestStatus.DECODING)
        s.append_token(2)
        s.mark_completed()

        assert s.generated_token_ids == [1, 2]
        assert s.get_ttft() == pytest.approx(1.0)
        assert s.get_e2e_latency() == pytest.approx(9.0)

    def test_failure_mid_decode_keeps_partial_output(self, clock):
        s = make_state(RequestStatus.WAITING, arrival_time=0.0)
        s.transition_to(RequestStatus.PREFILLING)
        s.transition_to(RequestStatus.DECODING)
        clock.now = 1.0
        s.append_token(5)
        clock.now = 2.0
        s.mark_failed("CUDA out of memory")

        assert s.status is RequestStatus.FAILED
        assert s.error == "CUDA out of memory"
        assert s.generated_token_ids == [5]
        assert s.get_ttft() == pytest.approx(1.0)
        assert s.get_tpot() is None
        assert s.get_itl() == []
        assert s.get_e2e_latency() == pytest.approx(2.0)

    def test_cancelled_while_queued_has_no_token_metrics(self, clock):
        s = make_state(RequestStatus.WAITING, arrival_time=0.0)
        clock.now = 0.5
        s.cancel()
        assert s.status is RequestStatus.CANCELLED
        assert s.get_ttft() is None
        assert s.get_tpot() is None
        assert s.get_itl() == []
        assert s.get_e2e_latency() == pytest.approx(0.5)

    def test_states_are_independent(self, clock):
        a = make_state(RequestStatus.DECODING, arrival_time=0.0)
        b = make_state(RequestStatus.DECODING, arrival_time=0.0)
        clock.now = 1.0
        a.append_token(1)
        a.mark_completed()
        assert b.status is RequestStatus.DECODING
        assert b.generated_token_ids == []
        assert b.completion_time is None
        assert a.request is not b.request
        assert a.request.request_id != b.request.request_id
