"""Pure planning and admission rules: no model, no tensors."""

import pytest

from custom_lllm_infereence_engine.engine.scheduler import (
    AdmissionPolicy,
    PlanRow,
    QueueFullError,
    WaitingQueue,
    choose_victim,
    plan_step,
)


def rows(*pendings):
    return [PlanRow(index=i, arrival=i, pending=p) for i, p in enumerate(pendings)]


class TestPlanStep:

    def test_every_decode_gets_one_token_even_over_budget(self):
        plan = plan_step(rows(1, 1, 1, 1), token_budget=2, chunk_size=8)
        assert plan == [(0, 1), (1, 1), (2, 1), (3, 1)]

    def test_prefill_shares_remaining_budget_in_arrival_order(self):
        # The decode takes 1 of 10, the first prefill takes the 8-token chunk, the second gets the last token.
        plan = plan_step(rows(1, 20, 20), token_budget=10, chunk_size=8)
        assert plan == [(0, 1), (1, 8), (2, 1)]

    def test_chunk_size_caps_each_prefill(self):
        assert plan_step(rows(50), token_budget=100, chunk_size=7) == [(0, 7)]

    def test_oldest_prefill_always_progresses(self):
        plan = plan_step(rows(1, 1, 1, 30), token_budget=3, chunk_size=8)
        assert (3, 1) in plan

    def test_empty_input_plans_nothing(self):
        assert plan_step([], token_budget=4, chunk_size=4) == []

    def test_invalid_budget_is_rejected(self):
        with pytest.raises(ValueError):
            plan_step(rows(1), token_budget=0, chunk_size=1)


class TestAdmissionAndQueue:

    def test_policy_rejects_non_positive_limits(self):
        with pytest.raises(ValueError):
            AdmissionPolicy(max_active_sequences=0)
        with pytest.raises(ValueError):
            AdmissionPolicy(prefill_chunk_size=-1)

    def test_policy_caps_active_sequences(self):
        policy = AdmissionPolicy(max_active_sequences=2)
        assert policy.can_admit(1) and not policy.can_admit(2)

    def test_queue_is_bounded_and_fifo(self):
        queue = WaitingQueue(2)
        queue.push("a")
        queue.push("b")
        with pytest.raises(QueueFullError):
            queue.push("c")
        assert queue.pop() == "a"

    def test_requeued_items_go_first(self):
        queue = WaitingQueue(1)
        queue.push("new")
        queue.push_front("preempted")
        assert queue.pop() == "preempted"

    def test_remove_by_predicate(self):
        queue = WaitingQueue(3)
        for item in ("a", "b"):
            queue.push(item)
        assert queue.remove(lambda item: item == "b") == "b"
        assert queue.remove(lambda item: item == "z") is None

    def test_victim_is_the_newest_admitted(self):
        assert choose_victim([1, 5, 3], admitted_order=lambda x: x) == 5
        assert choose_victim([], admitted_order=lambda x: x) is None
