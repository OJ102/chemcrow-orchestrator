"""Tests for the retry rules (retry.py): D2's 3 attempts, 1 s / 2 s waits, temporary vs permanent.

Run from the repo root, in the langgraph venv:
    python -m pytest orchestrator/tests -v

The tests never really wait: they pass a fake `sleep` that just writes down
how long it was asked to wait, and a fixed `rng` (random number) so the
jitter is predictable.
"""

import threading
import time

import pytest

from orchestrator import Tools, build_graph
from orchestrator.gate import PlaceholderGate, PlaceholderRanker
from orchestrator.interfaces import TemporaryToolError
from orchestrator.retry import (DeadlineExceeded, RetriesExhausted, ToolFailed, call_with_deadline,
                                call_with_retry)
from orchestrator.stubs import StubRetriever
from orchestrator.tests.fakes import CONFIG, POLICY, ListGenerator, TablePredictor


def tools_with(predictor) -> Tools:
    """The fake tools for a one-round run (molecule "CCO"), with the given predictor."""
    return Tools(retriever=StubRetriever(), generator=ListGenerator([["CCO"]]), predictor=predictor,
                 gate=PlaceholderGate(), ranker=PlaceholderRanker())


def invoke(graph, policy):
    """Run the graph once with the test config and the given policy; returns the final state."""
    return graph.invoke({"run_id": "r", "objective": "", "config": CONFIG, "policy": policy},
                        {"configurable": {"thread_id": "r"}})


class Flaky:
    """A fake tool call that raises the given errors in order, then returns "ok".

    Example: Flaky([TemporaryToolError("busy")]) fails once, then succeeds.
    It counts how many times it was called.
    """

    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)  # pop(0) takes the first one off the list
        return "ok"


def run(call, rng=lambda: 0.0):
    """Call call_with_retry with a fake sleep and a reporting list. Returns (result or error, waits, reports)."""
    waits, reports = [], []
    try:
        result = call_with_retry("generator", call, sleep=waits.append, rng=rng,
                                 report=lambda tool, attempt, code, error: reports.append((attempt, code)))
    except (RetriesExhausted, ToolFailed) as error:
        result = error
    return result, waits, reports


def test_success_first_time_needs_no_retry_and_reports_nothing():
    result, waits, reports = run(Flaky([]))
    assert result == "ok" and waits == [] and reports == []


def test_temporary_errors_are_retried_with_1s_then_2s_waits():
    call = Flaky([TemporaryToolError("busy"), TemporaryToolError("busy")])
    result, waits, reports = run(call)
    assert result == "ok" and call.calls == 3
    assert waits == [1.0, 2.0]  # D2: 1 s, then 2 s (jitter is 0 here)
    assert reports == [(1, "temporary_error"), (2, "temporary_error"), (3, "succeeded_after_retry")]


def test_three_temporary_failures_give_up_with_retries_exhausted():
    call = Flaky([TemporaryToolError("down")] * 3)
    result, waits, _ = run(call)
    assert isinstance(result, RetriesExhausted) and result.attempts == 3
    assert call.calls == 3 and waits == [1.0, 2.0]  # no wait after the last attempt


def test_permanent_errors_are_never_retried():
    call = Flaky([ValueError("invalid input")])
    result, waits, reports = run(call)
    assert isinstance(result, ToolFailed) and isinstance(result.error, ValueError)
    assert call.calls == 1 and waits == []  # D2: permanent errors are never retried
    assert reports == [(1, "permanent_error")]


@pytest.mark.parametrize("error", [TimeoutError("slow"), ConnectionError("network")])
def test_timeouts_and_connection_errors_count_as_temporary(error):
    result, _, _ = run(Flaky([error]))
    assert result == "ok"  # retried, then succeeded


def test_jitter_adds_at_most_a_quarter_second():
    _, waits, _ = run(Flaky([TemporaryToolError("busy")]), rng=lambda: 0.999)
    assert 1.0 < waits[0] < 1.25


# --- Deadlines (D2: 120 s per generation/prediction attempt; decision 2026-12-03) -------------
# The tests use deadlines of a few hundredths of a second instead of 120 s, so they stay fast.

@pytest.fixture
def release():
    """A "gate" that hung fake tools wait on. Opened after the test, so no thread is left stuck."""
    event = threading.Event()
    yield event  # the test runs here
    event.set()


def test_a_call_that_finishes_in_time_returns_normally():
    assert call_with_deadline(lambda: "ok", 1.0) == "ok"
    with pytest.raises(ValueError):  # its own errors come through unchanged
        call_with_deadline(Flaky([ValueError("bad")]), 1.0)


def test_a_hung_call_stops_being_waited_for(release):
    began = time.monotonic()
    with pytest.raises(DeadlineExceeded):
        call_with_deadline(release.wait, 0.05)  # release.wait() blocks until the gate opens
    assert time.monotonic() - began < 1.0  # gave up after ~0.05 s, not when the call ended


def test_late_attempts_are_retried_then_give_up(release):
    calls = []

    def hangs():
        calls.append(1)
        release.wait()

    waits = []
    with pytest.raises(RetriesExhausted) as caught:
        call_with_retry("predictor", hangs, sleep=waits.append, rng=lambda: 0.0, deadline=0.05)
    assert len(calls) == 3 and waits == [1.0, 2.0]  # a late attempt is TEMPORARY: retried
    assert isinstance(caught.value.last_error, DeadlineExceeded)


def test_the_graph_applies_the_policy_deadline_to_the_predictor(release):
    class HungPredictor:
        """A predictor that never answers (until the test ends)."""

        def predict(self, candidates):
            release.wait()

    graph = build_graph(tools_with(HungPredictor()), sleep=lambda seconds: None)  # no real waits
    policy = POLICY.model_copy(update={"deadlines_seconds": {"generation": 5.0, "prediction": 0.05}})
    with pytest.raises(RetriesExhausted) as caught:  # the worker turns this into DEPENDENCY_UNAVAILABLE
        invoke(graph, policy)
    assert caught.value.tool == "predictor"


def test_the_default_deadline_is_120_s_and_fast_tools_are_unaffected():
    assert POLICY.deadlines_seconds == {"generation": 120.0, "prediction": 120.0}
    assert invoke(build_graph(tools_with(TablePredictor({}))), POLICY)["status"] == "completed"
