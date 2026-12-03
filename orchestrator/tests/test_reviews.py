"""Tests for human reviews: handoffs to DFT/lab, feedback, and declines (api.py + storage.py).

Run from the repo root, in the langgraph venv:
    python -m pytest orchestrator/tests -v

Every test starts from the same finished run (the `run_id` fixture below):
  it1-c01  CCO  GOOD    -> Accept   -> on the SHORTLIST
  it1-c02  CCN  UNSURE  -> Escalate -> SET ASIDE
  it1-c03  CCC  OPAQUE  -> Revise   -> neither (it was revised in round 2)
Rounds 2 and 3 revise until the 3-round limit, so the run ends "completed".
"""

from uuid import uuid4

import pytest

from orchestrator.tests.fakes import GOOD, UNSURE, ListGenerator
from orchestrator.tests.test_api import AUTH, RUNS, client, error_of, post, run_body  # noqa: F401 (client is a fixture)
from orchestrator.tests.test_worker import make_worker

API = "/api/v1"
REVIEWER = {"X-Reviewer": "nyla"}  # who is acting (decision 2026-12-02)
MEASUREMENT = {"property": "pce_percent", "value": 7.9, "unit": "percentage_points",
               "conditions": {"device": "inverted"}, "source_ref": "lab notebook 12, p. 4"}


@pytest.fixture
def run_id(client, tmp_path):
    """Create a run through the API and let a worker finish it. Returns its run_id."""
    run_id = post(client, RUNS, run_body()).json()["run_id"]
    _, worker = make_worker(tmp_path, ListGenerator([["CCO", "CCN", "CCC"], ["CCCC"], ["CCCCC"]]),
                            table={"CCO": GOOD, "CCN": UNSURE})  # every other molecule: OPAQUE
    worker.process_next_run()
    assert client.get(f"{RUNS}/{run_id}", headers=AUTH).json()["status"] == "completed"
    return run_id


def handoff(client, run_id, candidate_id="it1-c01", destination="LAB", key=None, **headers):
    """POST a handoff as reviewer "nyla" (headers can override or add)."""
    return post(client, f"{RUNS}/{run_id}/handoffs",
                {"candidate_id": candidate_id, "destination": destination},
                key=key, **{**REVIEWER, **headers})


def decline(client, run_id, candidate_id="it1-c02", reason_code="SYNTHESIS_CONCERN"):
    return post(client, f"{RUNS}/{run_id}/reviews",
                {"candidate_id": candidate_id, "verdict": "declined",
                 "reason_code": reason_code, "note": "too many steps to make"}, **REVIEWER)


# --- Who can be handed off --------------------------------------------------------------------

def test_shortlisted_and_set_aside_candidates_can_be_handed_off(client, run_id):
    for candidate_id, destination in (("it1-c01", "LAB"), ("it1-c02", "DFT")):
        response = handoff(client, run_id, candidate_id, destination)
        assert response.status_code == 201
        assert response.json()["state"] == "requested" and response.json()["handoff_id"]


def test_other_candidates_are_refused(client, run_id):
    revised = handoff(client, run_id, "it1-c03")  # only revised, neither shortlisted nor set aside
    assert revised.status_code == 409 and error_of(revised)["code"] == "NOT_ELIGIBLE"
    unknown = handoff(client, run_id, "it9-c99")
    assert unknown.status_code == 404


def test_the_reviewer_header_is_required(client, run_id):
    response = post(client, f"{RUNS}/{run_id}/handoffs", {"candidate_id": "it1-c01", "destination": "LAB"})
    assert response.status_code == 422
    assert error_of(response)["details"][0]["field"] == "X-Reviewer"


def test_a_repeated_request_gives_the_same_handoff(client, run_id):
    key = str(uuid4())
    first = handoff(client, run_id, key=key).json()
    assert handoff(client, run_id, key=key).json() == first  # same key + body: same reply
    assert len(client.get(f"{RUNS}/{run_id}/handoffs", headers=AUTH).json()["items"]) == 1


# --- The handoff lifecycle --------------------------------------------------------------------

def test_handoff_lifecycle_with_feedback(client, run_id):
    handoff_id = handoff(client, run_id).json()["handoff_id"]
    feedback_url = f"{API}/handoffs/{handoff_id}/feedback"
    body = {"source_id": "lab-run-1", "measurements": [MEASUREMENT]}

    # Results can't arrive before DFT/lab confirmed they received it.
    early = post(client, feedback_url, body)
    assert early.status_code == 409 and error_of(early)["code"] == "INVALID_STATE"

    ack = post(client, f"{API}/handoffs/{handoff_id}/acknowledgements", {}, **{"X-Reviewer": "lab-tech"})
    assert ack.status_code == 200 and ack.json() == {"handoff_id": handoff_id, "state": "acknowledged"}
    again = post(client, f"{API}/handoffs/{handoff_id}/acknowledgements", {}, **REVIEWER)
    assert again.status_code == 409  # only a "requested" handoff can be acknowledged

    submitted = post(client, feedback_url, body)
    assert submitted.status_code == 202 and submitted.json()["state"] == "submitted"
    feedback_id = submitted.json()["feedback_id"]

    # The same source twice is refused; a new source is accepted (D2).
    duplicate = post(client, feedback_url, body)
    assert duplicate.status_code == 409 and error_of(duplicate)["code"] == "DUPLICATE_SOURCE"
    assert post(client, feedback_url, {**body, "source_id": "lab-run-2"}).status_code == 202

    shown = client.get(f"{API}/handoffs/{handoff_id}", headers=AUTH).json()
    assert shown["state"] == "results_received" and len(shown["feedback_ids"]) == 2
    assert shown["requested_by"] == "nyla" and shown["acknowledged_by"] == "lab-tech"

    feedback = client.get(f"{API}/feedback/{feedback_id}", headers=AUTH).json()
    assert feedback["state"] == "submitted" and feedback["snapshot_id"] is None
    assert feedback["measurements"][0]["value"] == 7.9 and feedback["submitted_by"] == "api"


def acknowledge(client, handoff_id):
    return post(client, f"{API}/handoffs/{handoff_id}/acknowledgements", {}, **REVIEWER)


def close(client, handoff_id):
    return post(client, f"{API}/handoffs/{handoff_id}/close", {}, **REVIEWER)


def cancel(client, handoff_id, note="lab is full this month"):
    return post(client, f"{API}/handoffs/{handoff_id}/cancel", {"note": note}, **REVIEWER)


# --- Ending a handoff: close and cancel (decision 2026-12-03) ----------------------------------

def test_a_handoff_with_results_can_be_closed_and_then_takes_no_more_feedback(client, run_id):
    handoff_id = handoff(client, run_id).json()["handoff_id"]
    acknowledge(client, handoff_id)
    early = close(client, handoff_id)  # no results yet: nothing to close
    assert early.status_code == 409 and error_of(early)["code"] == "INVALID_STATE"

    feedback_url = f"{API}/handoffs/{handoff_id}/feedback"
    post(client, feedback_url, {"source_id": "lab-run-1", "measurements": [MEASUREMENT]})
    closed = close(client, handoff_id)
    assert closed.status_code == 200 and closed.json() == {"handoff_id": handoff_id, "state": "closed"}

    late = post(client, feedback_url, {"source_id": "lab-run-2", "measurements": [MEASUREMENT]})
    assert late.status_code == 409 and error_of(late)["code"] == "INVALID_STATE"
    assert cancel(client, handoff_id).status_code == 409  # ending is final
    shown = client.get(f"{API}/handoffs/{handoff_id}", headers=AUTH).json()
    assert shown["state"] == "closed" and shown["ended_by"] == "nyla" and shown["end_note"] is None


@pytest.mark.parametrize("acknowledged_first", [False, True])
def test_a_handoff_can_be_cancelled_before_any_results(client, run_id, acknowledged_first):
    handoff_id = handoff(client, run_id).json()["handoff_id"]
    if acknowledged_first:
        acknowledge(client, handoff_id)
    cancelled = cancel(client, handoff_id)
    assert cancelled.status_code == 200 and cancelled.json()["state"] == "cancelled"
    shown = client.get(f"{API}/handoffs/{handoff_id}", headers=AUTH).json()
    assert shown["end_note"] == "lab is full this month"
    assert acknowledge(client, handoff_id).status_code == 409  # a cancelled handoff stays cancelled


def test_a_handoff_with_results_cant_be_cancelled(client, run_id):
    handoff_id = handoff(client, run_id).json()["handoff_id"]
    acknowledge(client, handoff_id)
    post(client, f"{API}/handoffs/{handoff_id}/feedback", {"source_id": "s1", "measurements": [MEASUREMENT]})
    response = cancel(client, handoff_id)
    assert response.status_code == 409 and error_of(response)["code"] == "INVALID_STATE"


def test_cancelling_frees_the_candidate_to_be_declined(client, run_id):
    handoff_id = handoff(client, run_id, "it1-c01").json()["handoff_id"]
    assert decline(client, run_id, "it1-c01").status_code == 409  # still handed off
    cancel(client, handoff_id)
    assert decline(client, run_id, "it1-c01").status_code == 201  # now it can be declined


def test_closing_and_cancelling_need_a_reviewer_and_a_known_handoff(client, run_id):
    handoff_id = handoff(client, run_id).json()["handoff_id"]
    assert post(client, f"{API}/handoffs/{handoff_id}/cancel", {}).status_code == 422  # no X-Reviewer
    assert close(client, uuid4()).status_code == 404
    assert cancel(client, uuid4()).status_code == 404
    cancel(client, handoff_id)
    events = client.get(f"{RUNS}/{run_id}/events", params={"limit": 100}, headers=AUTH).json()["items"]
    cancelled = [e for e in events if e["action"] == "handoff_cancelled"]
    assert len(cancelled) == 1 and cancelled[0]["actor_id"] == "reviewer:nyla"
    assert "full" not in (cancelled[0]["detail"] or "")  # the free-text note is never audited


@pytest.mark.parametrize("change", [
    {"measurements": []},                                      # at least one measurement
    {"measurements": [MEASUREMENT] * 101},                     # D2: at most 100
    {"measurements": [{**MEASUREMENT, "value": "high"}]},      # must be a number
    {"surprise": 1},                                           # unknown fields are refused
])
def test_bad_feedback_is_422(client, run_id, change):
    handoff_id = handoff(client, run_id).json()["handoff_id"]
    post(client, f"{API}/handoffs/{handoff_id}/acknowledgements", {}, **REVIEWER)
    response = post(client, f"{API}/handoffs/{handoff_id}/feedback",
                    {"source_id": "s1", "measurements": [MEASUREMENT], **change})
    assert response.status_code == 422


def test_unknown_handoff_and_feedback_are_404(client):
    assert client.get(f"{API}/handoffs/{uuid4()}", headers=AUTH).status_code == 404
    assert client.get(f"{API}/feedback/{uuid4()}", headers=AUTH).status_code == 404
    assert post(client, f"{API}/handoffs/{uuid4()}/acknowledgements", {}, **REVIEWER).status_code == 404


# --- Declines ---------------------------------------------------------------------------------

def test_declining_a_candidate_with_a_reason(client, run_id):
    response = decline(client, run_id)
    assert response.status_code == 201 and response.json()["verdict"] == "declined"
    again = decline(client, run_id)
    assert again.status_code == 409 and error_of(again)["code"] == "ALREADY_REVIEWED"
    # A declined candidate can't then be sent to the lab.
    blocked = handoff(client, run_id, "it1-c02")
    assert blocked.status_code == 409 and error_of(blocked)["code"] == "DECLINED"
    reviews = client.get(f"{RUNS}/{run_id}/reviews", headers=AUTH).json()["items"]
    assert [(r["candidate_id"], r["reason_code"], r["reviewer"]) for r in reviews] == [
        ("it1-c02", "SYNTHESIS_CONCERN", "nyla")]


def test_a_handed_off_candidate_cant_be_declined(client, run_id):
    handoff(client, run_id, "it1-c01")
    response = decline(client, run_id, "it1-c01")
    assert response.status_code == 409 and error_of(response)["code"] == "HANDOFF_EXISTS"


def test_unknown_reason_code_is_422(client, run_id):
    response = decline(client, run_id, reason_code="DONT_LIKE_IT")
    assert response.status_code == 422
    assert "reason_code" in [d["field"] for d in error_of(response)["details"]]


# --- The report and the audit log -------------------------------------------------------------

def test_reviews_appear_in_the_report_and_the_audit_log(client, run_id):
    handoff_id = handoff(client, run_id).json()["handoff_id"]
    decline(client, run_id)
    report = client.get(f"{RUNS}/{run_id}/report", headers=AUTH).json()
    assert [h["handoff_id"] for h in report["handoffs"]] == [handoff_id]
    assert [r["candidate_id"] for r in report["reviews"]] == ["it1-c02"]

    events = client.get(f"{RUNS}/{run_id}/events", params={"limit": 100}, headers=AUTH).json()["items"]
    review_events = [(e["action"], e["actor_id"], e["result_code"]) for e in events
                     if e["action"] in ("handoff_requested", "candidate_declined")]
    assert review_events == [("handoff_requested", "reviewer:nyla", "ok"),
                             ("candidate_declined", "reviewer:nyla", "SYNTHESIS_CONCERN")]
    # D2: no molecule text in the audit log, only candidate IDs.
    assert not any("CCO" in (e["detail"] or "") for e in events)
