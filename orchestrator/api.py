"""The web API (item 5): the "front door" Nyla's dashboard uses.

WHAT THIS FILE IS
-----------------
A web API is a set of web addresses that PROGRAMS send requests to. This one
follows D1's API contract (paths start with /api/v1, JSON in and out, D1's error
format), plus D2's cancel endpoint and two endpoints Nyla asked for:

  POST /api/v1/runs                       start a run -> 202 {run_id, status: "queued", created_at}
  GET  /api/v1/runs?status=&limit=        list runs, newest first            (Nyla)
  GET  /api/v1/runs/{run_id}              one run's status, settings, failure
  POST /api/v1/runs/{run_id}/cancel       ask a run to stop                  (D2)
  GET  /api/v1/runs/{run_id}/shortlist    the ranked results (completed runs only)
  GET  /api/v1/runs/{run_id}/report       everything about a run in one bundle (Nyla)
  GET  /api/v1/runs/{run_id}/events       the run's audit log, page by page  (D2 G4)
  GET  /api/v1/health                     is a worker running?               (our addition)

HUMAN REVIEWS of a run's results (2026-12-02). D2's C5 endpoints, as written:
  POST /api/v1/runs/{run_id}/handoffs              send a candidate to DFT or the LAB -> 201
  POST /api/v1/handoffs/{handoff_id}/acknowledgements  DFT/lab confirm they received it
  POST /api/v1/handoffs/{handoff_id}/feedback      results come back -> 202 "submitted"
  GET  /api/v1/handoffs/{handoff_id}               one handoff, with its feedback IDs
  GET  /api/v1/feedback/{feedback_id}              one feedback record
plus our additions:
  POST /api/v1/handoffs/{handoff_id}/close         results are in, the follow-up is done (2026-12-03)
  POST /api/v1/handoffs/{handoff_id}/cancel        call it off before any results     (2026-12-03)
  POST /api/v1/runs/{run_id}/reviews               DECLINE a candidate, with a reason code
  GET  /api/v1/runs/{run_id}/handoffs              a run's handoffs     (for the dashboard)
  GET  /api/v1/runs/{run_id}/reviews               a run's declines     (for the dashboard)
WHO is acting: everyone shares one API token, so the reviewer's name comes in an
`X-Reviewer` header (decision 2026-12-02), required for handoffs, acknowledgements,
closing, cancelling and declines. It's trusted as given until real user accounts (G1) exist.
NOT BUILT: checking feedback and publishing it into a new knowledge snapshot
(Kyle's C1 job), so feedback stays "submitted".

It never RUNS anything: POST /runs only records the run as "queued" and replies
at once (D1: 202 Accepted = "your order is in", not "it's done"). The separate
worker program (worker.py) picks it up. Both share the runs database.

Built with FastAPI (decision Q1): request and response shapes are pydantic
models (like the rest of our code), and FastAPI generates interactive
documentation at http://127.0.0.1:<port>/docs, where every endpoint can be tried in a browser.

SECURITY (decision Q4, Phase 1): the server only listens on 127.0.0.1 (this
machine), and every request must carry the shared API token:
    Authorization: Bearer <token>
Proper user accounts (D2's G1) are deferred.

Start it with:   python -m orchestrator serve --db runs --port 8100
"""

# logging: one line per request in runs/logs/api.log (see logs.py).
import logging

# secrets.compare_digest: compares two secrets safely (see require_token).
import secrets

# time.perf_counter: a precise stopwatch, to log how long each request took.
import time

# sqlite3: only to recognise "database unavailable" errors (-> 503).
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Mapping, Optional
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
# HTTPBearer: FastAPI's standard way to read "Authorization: Bearer <token>". Declaring
# it this way also adds an "Authorize" button to the /docs page.
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from .policies import POLICIES
from .runner import FINISHED, saved_state
from .state import (CANDIDATE_ID_PATTERN, DeclineReason, Policy, RunConfig, RunConstraints,
                    RunStatus, TargetType)
from .storage import (HandoffRecord, RunRecord, RunStore, StateConflict, _iso, _now,
                      body_fingerprint, make_checkpointer)
from .worker import STALE_AFTER

API_PREFIX = "/api/v1"  # D1: all paths begin with /api/v1
MAX_BODY_BYTES = 1024 * 1024  # D1: bodies over 1 MiB are refused (413)
# Phase 1 has ONE shared token, so every caller is the same caller as far as
# idempotency receipts are concerned (D2 keys receipts by caller).
SHARED_CALLER = "shared-token"
# How the API appears in the audit log (actor_id). With proper user accounts
# (deferred), this would become the user who made the request.
API_ACTOR = "api"

log = logging.getLogger("orchestrator.api")  # this file's channel in the operational log


# ============================================================================
# ERRORS in D1's format:
#   {"error": {"code": ..., "message": ..., "details": [{"field": ..., "reason": ...}]},
#    "request_id": ...}
# ============================================================================

class ApiError(Exception):
    """Raise this anywhere in an endpoint to reply with a D1-format error.

    Example: raise ApiError(404, "NOT_FOUND", "No run with that ID")
    """

    def __init__(self, status: int, code: str, message: str, details: Optional[list] = None):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.details = details or []  # [] when no particular field is to blame (D1)


def _error_response(request: Request, status: int, code: str, message: str,
                    details: Optional[list] = None) -> JSONResponse:
    """Build a D1-format error reply. The request_id helps find the request in logs."""
    request_id = getattr(request.state, "request_id", str(uuid4()))
    return JSONResponse(status_code=status, headers={"X-Request-ID": request_id}, content={
        "error": {"code": code, "message": message, "details": details or []},
        "request_id": request_id,
    })


def _field_details(errors: list) -> list:
    """Turn pydantic/FastAPI validation errors into D1 details: [{field, reason}].

    Each error has a "loc" (where it happened, e.g. ("body", "constraints",
    "avt_min_fraction")) and a "msg". "body"/"query"/"path"/"header" are dropped
    from the start, so the field reads like D1's example: "constraints.avt_min_fraction".
    """
    details = []
    for err in errors:
        loc = [str(part) for part in err.get("loc", ()) if part not in ("body", "query", "path", "header")]
        details.append({"field": ".".join(loc), "reason": err.get("msg", "invalid")})
    return details


# ============================================================================
# REQUEST SHAPES
# ============================================================================

class CreateRunRequest(BaseModel):
    """The body of POST /runs: D1's fields plus OUR additions (marked).

    extra="forbid": unknown fields are refused with 422 (D1).
    """

    model_config = ConfigDict(extra="forbid")

    # --- D1 fields ---
    knowledge_snapshot_id: UUID  # Kyle's knowledge snapshot. Stored ("pinned"); can't be verified yet.
    model_version: str = Field(min_length=1, max_length=64)  # Arleen's model. Pinned; not verifiable yet.
    policy_version: str = Field(min_length=1, max_length=64)  # must be in policies.py, else 422
    constraints: RunConstraints  # the three minimum targets (ranges checked by RunConstraints)
    candidate_limit: int = Field(default=20, ge=1, le=100)
    max_iterations: int = Field(default=3, ge=1, le=10)
    seed: int = Field(default=0, ge=0, le=2147483647)

    # --- OUR additions (decision Q3, 2026-11-08; agreed by the team as decision 6, 2026-12-02) ---
    # A run can't happen without knowing WHAT to design against WHICH partner, so
    # these two are REQUIRED. By D1's own rule, adding a required request field is a
    # breaking change, so D1 should be updated to include them. A request missing
    # either one is refused with 422 and the missing field named in "details".
    target_type: TargetType  # design "donor"s or "acceptor"s
    fixed_partner_smiles: str = Field(min_length=1, max_length=4096)  # the other half of every pair
    # Optional extras, off by default:
    objective: str = Field(default="", max_length=2000)  # the goal in plain English
    target_count: Optional[int] = Field(default=None, ge=1)  # finish early after this many Accepts
    patience: Optional[int] = Field(default=None, ge=1)  # stop after this many rounds without progress


class CancelRequest(BaseModel):
    """The body of POST /runs/{id}/cancel: must be exactly {} (D2)."""

    model_config = ConfigDict(extra="forbid")


class HandoffRequest(BaseModel):
    """The body of POST /runs/{id}/handoffs (D2 C5): send one candidate to DFT or the lab."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(pattern=CANDIDATE_ID_PATTERN)  # e.g. "it2-c05"
    destination: Literal["DFT", "LAB"]  # DFT = computer simulation; LAB = real measurement
    # D2: references to supporting evidence. There's no artifact store yet, so they
    # are stored but not checked. default_factory=list: [] if left out.
    evidence_refs: list[UUID] = Field(default_factory=list, max_length=50)


class AcknowledgeRequest(BaseModel):
    """The body of POST /handoffs/{id}/acknowledgements: must be exactly {} (D2)."""

    model_config = ConfigDict(extra="forbid")


class CloseHandoffRequest(BaseModel):
    """The body of POST /handoffs/{id}/close: must be exactly {} (like D2's cancel)."""

    model_config = ConfigDict(extra="forbid")


class CancelHandoffRequest(BaseModel):
    """The body of POST /handoffs/{id}/cancel: an optional reason, e.g. {"note": "lab is full"}."""

    model_config = ConfigDict(extra="forbid")

    note: str = Field(default="", max_length=2000)  # free text for humans; never audited


class MeasurementInput(BaseModel):
    """One measured value coming back from DFT or the lab (D2 C5 "MeasurementInput").

    Example: {"property": "pce_percent", "value": 7.9, "unit": "percentage_points",
              "conditions": {"device": "inverted"}, "source_ref": "lab-notebook-12 p4"}
    D2 says property/unit/conditions are checked against Kyle's versioned C1
    dictionary. That doesn't exist yet, so only the shape is checked here.
    """

    model_config = ConfigDict(extra="forbid")

    property: str = Field(min_length=1, max_length=64)  # what was measured
    # allow_inf_nan=False: refuse infinity and "not a number" (D2: finite values only)
    value: float = Field(allow_inf_nan=False)
    unit: str = Field(min_length=1, max_length=32)
    conditions: dict = Field(default_factory=dict)  # how it was measured (free-form for now)
    source_ref: str = Field(min_length=1, max_length=256)  # where exactly it comes from


class FeedbackRequest(BaseModel):
    """The body of POST /handoffs/{id}/feedback (D2 C5)."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1, max_length=128)  # one ID per submission; a correction needs a new one
    measurements: list[MeasurementInput] = Field(min_length=1, max_length=100)  # D2: at most 100
    artifact_refs: list[UUID] = Field(default_factory=list, max_length=50)  # stored, not checked yet


class ReviewRequest(BaseModel):
    """The body of POST /runs/{id}/reviews (our addition): DECLINE one candidate.

    Example: {"candidate_id": "it1-c03", "verdict": "declined",
              "reason_code": "SYNTHESIS_CONCERN", "note": "needs a 9-step synthesis"}
    "verdict" has one allowed value for now; it's there so other verdicts can be
    added later without changing the shape. (Approving = creating a handoff.)
    """

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(pattern=CANDIDATE_ID_PATTERN)
    verdict: Literal["declined"]
    reason_code: DeclineReason  # one code from the fixed list in state.py (required, per Nyla)
    note: str = Field(default="", max_length=2000)  # optional explanation for humans


# ============================================================================
# THE APP
# ============================================================================

def create_app(runs_dir: Path, api_token: str,
               policies: Mapping[str, Policy] = POLICIES) -> FastAPI:
    """Build the web API for the runs stored in runs_dir.

    Parameters:
        runs_dir  - the folder with runs.db and checkpoints.db (the worker must use the same one)
        api_token - the shared secret every request must send as "Authorization: Bearer <token>"
        policies  - the policy registry (tests pass their own)

    Returns a FastAPI app. `serve` runs it with uvicorn; tests use FastAPI's TestClient.
    """
    if not api_token:
        raise ValueError("an API token is required")
    checkpointer = make_checkpointer(runs_dir)  # read-only use: shortlist, report, live iteration

    def get_store():
        """Give each request its OWN connection to runs.db, and close it afterwards.

        The server answers requests on several threads at once, and one SQLite
        connection must not be shared between threads. A function that `yield`s
        is FastAPI's way to do "set up, hand over, clean up".
        """
        store = RunStore(runs_dir)
        try:
            yield store
        finally:
            store.close()

    # auto_error=False: if the header is missing, give us None instead of FastAPI's
    # own error, so we can reply in D1's error format.
    bearer = HTTPBearer(auto_error=False)

    def require_token(credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer)) -> None:
        """Refuse the request (401) unless it carries "Authorization: Bearer <the token>".

        secrets.compare_digest compares in constant time, so an attacker can't
        guess the token character by character from how long the check takes.
        """
        if credentials is None or not secrets.compare_digest(credentials.credentials.encode(),
                                                             api_token.encode()):
            raise ApiError(401, "UNAUTHENTICATED", "Missing or invalid API token")

    app = FastAPI(
        title="Transparent-OPV Orchestrator API",
        version="v1",
        description="D1/D2 run API for the transparent-OPV capstone. FAKE tools for now.",
        dependencies=[Depends(require_token)],  # every endpoint checks the token
    )

    # --- Checks that apply to every request ("middleware" runs around each request) ---
    @app.middleware("http")
    async def request_basics(request: Request, call_next):
        """Give each request an ID, and refuse oversized or non-JSON POSTs (D1: 413, 415)."""
        request.state.request_id = str(uuid4())
        if request.method == "POST":
            if int(request.headers.get("content-length") or 0) > MAX_BODY_BYTES:
                return _error_response(request, 413, "PAYLOAD_TOO_LARGE", "Body exceeds 1 MiB")
            if not request.headers.get("content-type", "").startswith("application/json"):
                return _error_response(request, 415, "UNSUPPORTED_MEDIA_TYPE",
                                       "Content-Type must be application/json")
        began = time.perf_counter()
        response = await call_next(request)  # let the endpoint handle it
        response.headers["X-Request-ID"] = request.state.request_id
        # Operational log: method, path, status, time, request id. Never bodies or tokens.
        log.info("%s %s -> %d (%.0f ms) request_id=%s", request.method, request.url.path,
                 response.status_code, (time.perf_counter() - began) * 1000, request.state.request_id)
        return response

    # --- Turn every kind of error into D1's error format ---
    @app.exception_handler(ApiError)
    async def on_api_error(request: Request, exc: ApiError):
        return _error_response(request, exc.status, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError):
        """Bad input: 400 if the body isn't even valid JSON, otherwise 422 with the fields to blame."""
        if any(err.get("type") == "json_invalid" for err in exc.errors()):
            return _error_response(request, 400, "MALFORMED_JSON", "The request body cannot be parsed as JSON")
        return _error_response(request, 422, "VALIDATION_ERROR", "Invalid request",
                               _field_details(exc.errors()))

    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(request: Request, exc: StarletteHTTPException):
        """Unknown addresses (404) and wrong methods (405), in D1's format."""
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        return _error_response(request, exc.status_code, code, str(exc.detail))

    @app.exception_handler(StateConflict)
    async def on_state_conflict(request: Request, exc: StateConflict):
        """A review change not allowed in the record's current state (storage.py) -> 409."""
        return _error_response(request, 409, exc.code, exc.message)

    @app.exception_handler(sqlite3.OperationalError)
    async def on_database_error(request: Request, exc: sqlite3.OperationalError):
        """The database is busy or unreachable: D1 says 503, safe to retry with the same key."""
        return _error_response(request, 503, "DEPENDENCY_UNAVAILABLE", "The run database is unavailable")

    @app.exception_handler(Exception)
    async def on_unexpected_error(request: Request, exc: Exception):
        """Anything else: 500, WITHOUT the internal error details (D1: no stack traces exposed).

        The full details go to the operational log instead (api.log), with the
        request_id, so whoever runs the server can find out what went wrong.
        """
        log.error("unexpected error, request_id=%s", getattr(request.state, "request_id", "?"),
                  exc_info=exc)
        return _error_response(request, 500, "INTERNAL_ERROR", "Unexpected server failure")

    # --- Helpers shared by the endpoints ---
    def check_key(idempotency_key: Optional[str]) -> str:
        """D1: every POST needs an Idempotency-Key header that is a UUID."""
        try:
            return str(UUID(idempotency_key or ""))
        except ValueError:
            raise ApiError(422, "VALIDATION_ERROR", "Invalid request", [{
                "field": "Idempotency-Key", "reason": "Required header; must be a UUID"}]) from None

    def replay(receipt: dict, body_hash: str) -> JSONResponse:
        """Answer a repeated POST from its receipt (D1 idempotency rules).

        Same key + same body -> the SAME reply as the first time (nothing new happens).
        Same key + different body -> 409 CONFLICT.
        """
        if receipt["body_hash"] != body_hash:
            raise ApiError(409, "CONFLICT", "Idempotency-Key was already used with a different body")
        headers = ({"Location": f"{API_PREFIX}/runs/{receipt['response']['run_id']}"}
                   if receipt["status_code"] == 202 and "created_at" in receipt["response"] else {})
        return JSONResponse(receipt["response"], status_code=receipt["status_code"], headers=headers)

    def find_run(store: RunStore, run_id: UUID) -> RunRecord:
        """The run with this ID, or a 404 error."""
        record = store.get(str(run_id))
        if record is None:
            raise ApiError(404, "NOT_FOUND", f"No run with run_id {run_id}")
        return record

    def require_reviewer(x_reviewer: Optional[str] = Header(default=None, alias="X-Reviewer")) -> str:
        """WHO is acting, from the X-Reviewer header (required; decision 2026-12-02).

        Used with Depends(...) on the endpoints that need a human reviewer.
        Missing, blank or over 128 characters -> 422 naming the header.
        """
        name = (x_reviewer or "").strip()
        if not name or len(name) > 128:
            raise ApiError(422, "VALIDATION_ERROR", "Invalid request", [{
                "field": "X-Reviewer",
                "reason": "Required header: the reviewer's name or ID (1-128 characters)"}])
        return name

    def post_once(store: RunStore, endpoint: str, key: str, body_hash: str, status_code: int,
                  response: dict, change) -> JSONResponse:
        """The idempotency pattern for the review POSTs (D1, like create_run).

        Same key seen before -> the stored reply (or 409 if the body differs).
        Otherwise call change(receipt), which makes the change AND saves the
        receipt in one transaction (storage.py). If it returns False, an identical
        request saved its receipt a moment ago, so reply as that one did.
        """
        receipt = store.find_receipt(SHARED_CALLER, endpoint, key)
        if receipt:
            return replay(receipt, body_hash)
        done = change({"caller_id": SHARED_CALLER, "endpoint": endpoint, "key": key,
                       "body_hash": body_hash, "status_code": status_code, "response": response})
        if not done:
            return replay(store.find_receipt(SHARED_CALLER, endpoint, key), body_hash)
        return JSONResponse(response, status_code=status_code)

    def candidate_standing(record: RunRecord, candidate_id: str) -> tuple[bool, bool]:
        """Where a candidate stands in a run: (shortlisted, set_aside).

        Raises 404 if the run has no candidate with that ID (D2: "missing pair 404").
        Shortlisted = on the ranked list of a COMPLETED run (D1: only completed runs
        have a shortlist). Set aside = escalated, which counts even while the run
        is still going (D2: escalation doesn't pause the run).
        """
        saved = saved_state(checkpointer, record.run_id)
        if candidate_id not in {c.candidate_id for c in saved.get("history", [])}:
            raise ApiError(404, "NOT_FOUND", f"Run {record.run_id} has no candidate {candidate_id!r}")
        shortlisted = (record.status == "completed"
                       and candidate_id in {c.candidate_id for c in saved.get("ranked", [])})
        set_aside = candidate_id in {c.candidate_id for c in saved.get("escalated", [])}
        return shortlisted, set_aside

    def handoff_view(handoff: HandoffRecord) -> dict:
        """A handoff in D2's GET /handoffs/{id} shape, plus our extra fields (marked)."""
        return {
            "handoff_id": handoff.handoff_id, "run_id": handoff.run_id,
            "candidate_id": handoff.candidate_id, "destination": handoff.destination,
            "state": handoff.state, "feedback_ids": handoff.feedback_ids,
            # our additions:
            "requested_by": handoff.requested_by, "acknowledged_by": handoff.acknowledged_by,
            "ended_by": handoff.ended_by, "end_note": handoff.end_note,
            "evidence_refs": handoff.evidence_refs,
            "created_at": handoff.created_at, "updated_at": handoff.updated_at,
        }

    def find_handoff(store: RunStore, handoff_id: UUID) -> HandoffRecord:
        """The handoff with this ID, or a 404 error."""
        handoff = store.get_handoff(str(handoff_id))
        if handoff is None:
            raise ApiError(404, "NOT_FOUND", f"No handoff with handoff_id {handoff_id}")
        return handoff

    def run_view(record: RunRecord, live: bool = False) -> dict:
        """A run in D1's "Run" shape (plus our additions stop_reason and cancel_requested).

        live=True: for a RUNNING run, read the current iteration from its latest
        checkpoint (the runs table is only updated when the run ends).
        """
        iteration = record.iteration
        if live and record.status == "running":
            iteration = saved_state(checkpointer, record.run_id).get("iteration", iteration)
        cfg = record.config
        return {
            "run_id": record.run_id,
            "status": record.status,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
            "iteration": iteration,
            "config": {
                "knowledge_snapshot_id": record.knowledge_snapshot_id,
                "model_version": record.model_version,
                "policy_version": record.policy_version,
                "constraints": cfg.constraints.model_dump(),
                "candidate_limit": cfg.candidate_limit,
                "max_iterations": cfg.max_iterations,
                "seed": cfg.seed,
                # our additions:
                "target_type": cfg.target_type,
                "fixed_partner_smiles": cfg.fixed_partner_smiles,
                "target_count": cfg.target_count,
                "patience": cfg.patience,
            },
            "prediction_batch_id": None,  # D1 field; needs D2's batch records (not built yet)
            # D1: {code, message} for failed runs. The code says WHY (decision Q7):
            # DEPENDENCY_UNAVAILABLE, TOOL_ERROR, ALL_PREDICTIONS_FAILED, UNKNOWN_POLICY, INTERNAL_ERROR.
            "failure": ({"code": record.failure_code or "INTERNAL_ERROR", "message": record.failure}
                        if record.status == "failed" and record.failure else None),
            # our additions:
            "stop_reason": record.stop_reason,
            "cancel_requested": record.cancel_requested,
        }

    # ========================================================================
    # ENDPOINTS
    # ========================================================================

    @app.post(f"{API_PREFIX}/runs", status_code=202)
    def create_run(body: CreateRunRequest, request: Request, store: RunStore = Depends(get_store),
                   idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key")):
        """Record a new run as "queued" and reply at once (D1). The worker runs it later."""
        key = check_key(idempotency_key)
        endpoint = "POST /runs"
        body_hash = body_fingerprint(body.model_dump(mode="json"))
        receipt = store.find_receipt(SHARED_CALLER, endpoint, key)
        if receipt:  # seen this key before: same reply as last time, or 409
            return replay(receipt, body_hash)
        if body.policy_version not in policies:
            raise ApiError(422, "VALIDATION_ERROR", "Invalid request", [{
                "field": "policy_version", "reason": "Unknown or unregistered policy version"}])
        try:  # RunConfig also checks that the partner is a real molecule
            config = RunConfig(target_type=body.target_type,
                               fixed_partner_smiles=body.fixed_partner_smiles,
                               constraints=body.constraints, candidate_limit=body.candidate_limit,
                               max_iterations=body.max_iterations, seed=body.seed,
                               target_count=body.target_count, patience=body.patience)
        except ValidationError as error:
            raise ApiError(422, "VALIDATION_ERROR", "Invalid request",
                           _field_details(error.errors())) from None
        run_id = str(uuid4())
        response = {"run_id": run_id, "status": "queued", "created_at": _now()}
        created = store.create_with_receipt(
            run_id, body.objective, config, body.policy_version,
            str(body.knowledge_snapshot_id), body.model_version,
            caller_id=SHARED_CALLER, endpoint=endpoint, key=key, body_hash=body_hash,
            status_code=202, response=response,
            actor=API_ACTOR, request_id=request.state.request_id)  # audit: who and which request
        if not created:  # an identical request won the race a moment ago: reply as it did
            return replay(store.find_receipt(SHARED_CALLER, endpoint, key), body_hash)
        return JSONResponse(response, status_code=202,
                            headers={"Location": f"{API_PREFIX}/runs/{run_id}"})

    @app.get(f"{API_PREFIX}/runs")
    def list_runs(status: Optional[RunStatus] = None, limit: int = Query(default=20, ge=1, le=100),
                  store: RunStore = Depends(get_store)):
        """The most recent runs, optionally only one status (Nyla's run picker)."""
        return {"items": [run_view(r) for r in store.list(status=status, limit=limit)]}

    @app.get(f"{API_PREFIX}/runs/{{run_id}}")
    def get_run(run_id: UUID, store: RunStore = Depends(get_store)):
        """One run (D1). A malformed ID -> 422, an unknown one -> 404. Never advances the run."""
        return run_view(find_run(store, run_id), live=True)

    @app.post(f"{API_PREFIX}/runs/{{run_id}}/cancel", status_code=202)
    def cancel_run(run_id: UUID, body: CancelRequest, request: Request,
                   store: RunStore = Depends(get_store),
                   idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key")):
        """Ask a run to stop (D2). It ends "stopped", reason "cancelled", keeping work done so far.

        A finished (or failed) run -> 409 RUN_CLOSED. A queued run stops at once;
        a running one stops before its next step.
        """
        key = check_key(idempotency_key)
        endpoint = f"POST /runs/{run_id}/cancel"
        body_hash = body_fingerprint(body.model_dump(mode="json"))
        receipt = store.find_receipt(SHARED_CALLER, endpoint, key)
        if receipt:
            return replay(receipt, body_hash)
        record = find_run(store, run_id)
        if record.status in FINISHED or record.status == "failed":
            raise ApiError(409, "RUN_CLOSED", f"Run already ended with status {record.status!r}")
        record = store.request_cancel(record.run_id, actor=API_ACTOR,
                                      request_id=request.state.request_id)
        response = {"run_id": record.run_id, "status": record.status, "cancel_requested": True}
        store.save_receipt(caller_id=SHARED_CALLER, endpoint=endpoint, key=key, body_hash=body_hash,
                           status_code=202, response=response)
        return JSONResponse(response, status_code=202)

    @app.get(f"{API_PREFIX}/runs/{{run_id}}/shortlist")
    def get_shortlist(run_id: UUID, limit: int = Query(default=10, ge=1, le=100),
                      store: RunStore = Depends(get_store)):
        """The ranked accepted pairs (D1). Only completed runs have one: otherwise 409."""
        record = find_run(store, run_id)
        if record.status != "completed":
            raise ApiError(409, "RESULTS_NOT_READY", f"Run status is {record.status!r}, not 'completed'")
        ranked = saved_state(checkpointer, record.run_id).get("ranked", [])
        items = []
        for rank, cand in enumerate(ranked[:limit], start=1):  # enumerate(..., start=1) counts 1, 2, 3...
            p = cand.prediction
            items.append({
                "rank": rank, "candidate_id": cand.candidate_id,
                "donor_smiles": cand.donor_smiles, "acceptor_smiles": cand.acceptor_smiles,
                "values": p.values.model_dump(), "uncertainty": p.uncertainty.model_dump(),
                "in_domain": p.in_domain, "rationale": cand.decision.rationale,
                "risk_flags": cand.decision.risk_flags,
                "prediction_batch_id": None,  # D1 field; batch records not built yet
                "parent_candidate_id": cand.parent_candidate_id,  # our addition (lineage)
            })
        return {"run_id": record.run_id, "generated_at": record.updated_at,
                "model_version": record.model_version, "policy_version": record.policy_version,
                "items": items}

    @app.get(f"{API_PREFIX}/runs/{{run_id}}/report")
    def get_report(run_id: UUID, store: RunStore = Depends(get_store)):
        """EVERYTHING about a run in one bundle (Nyla's request, 2026-10-22).

        Every candidate with its iteration, parent, chemistry violations,
        prediction, gate decision and near-miss numbers; the shortlist; the
        set-aside (escalated) pile; the ranked near misses; failed predictions;
        how the run ended; and the pinned versions. Works for running runs too
        (a partial report). A queued run has nothing yet -> 409.
        """
        record = find_run(store, run_id)
        if record.status == "queued":
            raise ApiError(409, "RESULTS_NOT_READY", "Run has not started yet")
        saved = saved_state(checkpointer, record.run_id)

        def ids(key: str) -> list:
            """The candidate_ids in one of the saved lists."""
            return [c.candidate_id for c in saved.get(key, [])]

        return {
            "run": run_view(record, live=True),
            "pinned_versions": {"knowledge_snapshot_id": record.knowledge_snapshot_id,
                                "model_version": record.model_version,
                                "policy_version": record.policy_version},
            "stop_reason": record.stop_reason,
            "active_seconds": saved.get("active_seconds", 0.0),  # working time used (decision Q3)
            "shortlist_ids": ids("ranked"),  # accepted, best first
            "escalated_ids": ids("escalated"),  # set aside for DFT/lab review
            "near_miss_ids": ids("near_misses"),  # closest to passing first (formula NM-3)
            "failed_prediction_ids": ids("failed_predictions"),
            # every candidate ever made, in full (model_dump(mode="json") = as plain JSON data)
            "candidates": [c.model_dump(mode="json") for c in saved.get("history", [])],
            # The run's audit log is long, so it has its own (paged) endpoint:
            "events": f"{API_PREFIX}/runs/{record.run_id}/events",
            # HUMAN REVIEWS (2026-12-02): candidates sent to DFT/lab, and declines.
            "handoffs": [handoff_view(h) for h in store.list_handoffs(record.run_id)],
            "reviews": [r.model_dump() for r in store.list_reviews(record.run_id)],
            # Parts of Nyla's request that don't exist in the system yet:
            "not_yet_available": [
                "feedback validation and knowledge-snapshot publishing: Kyle's C1 (feedback stays 'submitted')",
                "prediction_batch_id: needs D2 PredictionBatch records",
            ],
        }

    @app.get(f"{API_PREFIX}/runs/{{run_id}}/events")
    def list_events(run_id: UUID, limit: int = Query(default=50, ge=1, le=100),
                    cursor: Optional[str] = Query(default=None, max_length=256),
                    store: RunStore = Depends(get_store)):
        """A run's AUDIT LOG, oldest first, one page at a time (D2 G4).

        Each event: who (actor_id), what (action), how it went (result_code),
        where (phase), which attempt, and a short detail (never SMILES).
        Paging: if there may be more events, the reply has a `next_cursor`; pass
        it back as ?cursor=... to get the next page. An invalid cursor -> 422 (D2).
        """
        record = find_run(store, run_id)
        after = 0
        if cursor is not None:
            if not cursor.isdigit():  # our cursors are always the position number of the last event
                raise ApiError(422, "VALIDATION_ERROR", "Invalid request",
                               [{"field": "cursor", "reason": "Not a cursor returned by this endpoint"}])
            after = int(cursor)
        events = store.list_events(record.run_id, limit=limit, after_seq=after)
        # A full page might mean more events follow: give the position to continue from.
        next_cursor = str(events[-1]["seq"]) if len(events) == limit else None
        return {"items": events, "next_cursor": next_cursor}

    # ------------------------------------------------------------------------
    # HUMAN REVIEWS (D2 C5 + our additions, 2026-12-02)
    # ------------------------------------------------------------------------

    @app.post(f"{API_PREFIX}/runs/{{run_id}}/handoffs", status_code=201)
    def create_handoff(run_id: UUID, body: HandoffRequest, request: Request,
                       store: RunStore = Depends(get_store),
                       reviewer: str = Depends(require_reviewer),
                       idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key")):
        """Send one candidate to DFT or the LAB (D2) -> 201 {handoff_id, state: "requested"}.

        Allowed only for a SHORTLISTED or SET-ASIDE (escalated) candidate (D2),
        otherwise 409 NOT_ELIGIBLE. Unknown run or candidate -> 404. A declined
        candidate -> 409 DECLINED.
        """
        key = check_key(idempotency_key)
        endpoint = f"POST /runs/{run_id}/handoffs"
        body_hash = body_fingerprint(body.model_dump(mode="json"))
        receipt = store.find_receipt(SHARED_CALLER, endpoint, key)
        if receipt:  # checked first, so a repeated request gets its first reply even if things changed since
            return replay(receipt, body_hash)
        record = find_run(store, run_id)
        shortlisted, set_aside = candidate_standing(record, body.candidate_id)
        if not (shortlisted or set_aside):
            raise ApiError(409, "NOT_ELIGIBLE", "Only shortlisted or set-aside (escalated) candidates "
                                                "can be handed off")
        handoff_id = str(uuid4())
        response = {"handoff_id": handoff_id, "state": "requested"}
        return post_once(store, endpoint, key, body_hash, 201, response, lambda r: store.create_handoff(
            handoff_id, record.run_id, body.candidate_id, body.destination,
            [str(ref) for ref in body.evidence_refs], requested_by=reviewer, receipt=r,
            request_id=request.state.request_id))

    @app.post(f"{API_PREFIX}/handoffs/{{handoff_id}}/acknowledgements", status_code=200)
    def acknowledge_handoff(handoff_id: UUID, body: AcknowledgeRequest, request: Request,
                            store: RunStore = Depends(get_store),
                            reviewer: str = Depends(require_reviewer),
                            idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key")):
        """DFT/lab confirm they received the handoff (D2) -> 200 {handoff_id, state: "acknowledged"}.

        Only a "requested" handoff can be acknowledged, otherwise 409 INVALID_STATE.
        """
        key = check_key(idempotency_key)
        endpoint = f"POST /handoffs/{handoff_id}/acknowledgements"
        body_hash = body_fingerprint(body.model_dump(mode="json"))
        find_handoff(store, handoff_id)  # 404 if unknown
        response = {"handoff_id": str(handoff_id), "state": "acknowledged"}
        return post_once(store, endpoint, key, body_hash, 200, response, lambda r: store.acknowledge_handoff(
            str(handoff_id), acknowledged_by=reviewer, receipt=r, request_id=request.state.request_id))

    @app.post(f"{API_PREFIX}/handoffs/{{handoff_id}}/close", status_code=200)
    def close_handoff(handoff_id: UUID, body: CloseHandoffRequest, request: Request,
                      store: RunStore = Depends(get_store),
                      reviewer: str = Depends(require_reviewer),
                      idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key")):
        """The follow-up is finished (our endpoint for D2's last step) -> 200 {handoff_id, state: "closed"}.

        Only a handoff whose results came back ("results_received") can be closed,
        otherwise 409 INVALID_STATE. After closing, no more feedback is accepted.
        """
        key = check_key(idempotency_key)
        endpoint = f"POST /handoffs/{handoff_id}/close"
        body_hash = body_fingerprint(body.model_dump(mode="json"))
        find_handoff(store, handoff_id)  # 404 if unknown
        response = {"handoff_id": str(handoff_id), "state": "closed"}
        return post_once(store, endpoint, key, body_hash, 200, response, lambda r: store.end_handoff(
            str(handoff_id), "closed", ended_by=reviewer, receipt=r, request_id=request.state.request_id))

    @app.post(f"{API_PREFIX}/handoffs/{{handoff_id}}/cancel", status_code=200)
    def cancel_handoff(handoff_id: UUID, body: CancelHandoffRequest, request: Request,
                       store: RunStore = Depends(get_store),
                       reviewer: str = Depends(require_reviewer),
                       idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key")):
        """Call a handoff off before any results came back -> 200 {handoff_id, state: "cancelled"}.

        Only a "requested" or "acknowledged" handoff can be cancelled, otherwise 409
        INVALID_STATE. The candidate is then free to be handed off again or declined.
        """
        key = check_key(idempotency_key)
        endpoint = f"POST /handoffs/{handoff_id}/cancel"
        body_hash = body_fingerprint(body.model_dump(mode="json"))
        find_handoff(store, handoff_id)  # 404 if unknown
        response = {"handoff_id": str(handoff_id), "state": "cancelled"}
        return post_once(store, endpoint, key, body_hash, 200, response, lambda r: store.end_handoff(
            str(handoff_id), "cancelled", ended_by=reviewer, note=body.note, receipt=r,
            request_id=request.state.request_id))

    @app.post(f"{API_PREFIX}/handoffs/{{handoff_id}}/feedback", status_code=202)
    def submit_feedback(handoff_id: UUID, body: FeedbackRequest, request: Request,
                        store: RunStore = Depends(get_store),
                        x_reviewer: Optional[str] = Header(default=None, alias="X-Reviewer"),
                        idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key")):
        """Results come back for a handoff (D2) -> 202 {feedback_id, state: "submitted"}.

        202 = accepted, not yet checked: validating it and publishing it into a new
        knowledge snapshot is Kyle's C1 job (not built yet). X-Reviewer is optional
        here (results may come from an outside lab); without it the sender is "api".
        The handoff must be acknowledged first (409 INVALID_STATE), and a source_id
        can only be sent once per handoff (409 DUPLICATE_SOURCE).
        """
        key = check_key(idempotency_key)
        endpoint = f"POST /handoffs/{handoff_id}/feedback"
        body_hash = body_fingerprint(body.model_dump(mode="json"))
        find_handoff(store, handoff_id)
        feedback_id = str(uuid4())
        response = {"feedback_id": feedback_id, "state": "submitted"}
        sender = (x_reviewer or "").strip()[:128] or "api"
        return post_once(store, endpoint, key, body_hash, 202, response, lambda r: store.add_feedback(
            feedback_id, str(handoff_id), body.source_id,
            [m.model_dump() for m in body.measurements], [str(ref) for ref in body.artifact_refs],
            submitted_by=sender, receipt=r, request_id=request.state.request_id))

    @app.get(f"{API_PREFIX}/handoffs/{{handoff_id}}")
    def get_handoff(handoff_id: UUID, store: RunStore = Depends(get_store)):
        """One handoff with its feedback IDs (D2 shape plus who/when)."""
        return handoff_view(find_handoff(store, handoff_id))

    @app.get(f"{API_PREFIX}/feedback/{{feedback_id}}")
    def get_feedback(feedback_id: UUID, store: RunStore = Depends(get_store)):
        """One feedback record (D2 shape, plus the measurements and who sent it)."""
        feedback = store.get_feedback(str(feedback_id))
        if feedback is None:
            raise ApiError(404, "NOT_FOUND", f"No feedback with feedback_id {feedback_id}")
        return {
            "feedback_id": feedback.feedback_id, "handoff_id": feedback.handoff_id,
            "state": feedback.state, "rejection_reason": feedback.rejection_reason,
            "snapshot_id": feedback.snapshot_id,
            # our additions:
            "source_id": feedback.source_id, "measurements": feedback.measurements,
            "artifact_refs": feedback.artifact_refs, "submitted_by": feedback.submitted_by,
            "received_at": feedback.received_at,
        }

    @app.post(f"{API_PREFIX}/runs/{{run_id}}/reviews", status_code=201)
    def decline_candidate(run_id: UUID, body: ReviewRequest, request: Request,
                          store: RunStore = Depends(get_store),
                          reviewer: str = Depends(require_reviewer),
                          idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key")):
        """DECLINE a candidate with a reason code (our addition) -> 201 {review_id, verdict}.

        Any candidate of the run can be declined (most often a set-aside one).
        Already declined -> 409 ALREADY_REVIEWED; already handed off -> 409 HANDOFF_EXISTS.
        """
        key = check_key(idempotency_key)
        endpoint = f"POST /runs/{run_id}/reviews"
        body_hash = body_fingerprint(body.model_dump(mode="json"))
        receipt = store.find_receipt(SHARED_CALLER, endpoint, key)
        if receipt:
            return replay(receipt, body_hash)
        record = find_run(store, run_id)
        candidate_standing(record, body.candidate_id)  # 404 if the run has no such candidate
        review_id = str(uuid4())
        response = {"review_id": review_id, "candidate_id": body.candidate_id, "verdict": body.verdict}
        return post_once(store, endpoint, key, body_hash, 201, response, lambda r: store.add_review(
            review_id, record.run_id, body.candidate_id, body.reason_code, body.note,
            reviewer=reviewer, receipt=r, request_id=request.state.request_id))

    @app.get(f"{API_PREFIX}/runs/{{run_id}}/handoffs")
    def list_handoffs(run_id: UUID, store: RunStore = Depends(get_store)):
        """A run's handoffs, oldest first (our addition, for the dashboard)."""
        record = find_run(store, run_id)
        return {"items": [handoff_view(h) for h in store.list_handoffs(record.run_id)]}

    @app.get(f"{API_PREFIX}/runs/{{run_id}}/reviews")
    def list_reviews(run_id: UUID, store: RunStore = Depends(get_store)):
        """A run's declines, oldest first (our addition, for the dashboard)."""
        record = find_run(store, run_id)
        return {"items": [r.model_dump() for r in store.list_reviews(record.run_id)]}

    @app.get(f"{API_PREFIX}/health")
    def health(store: RunStore = Depends(get_store)):
        """Is the API up, and has a worker been seen recently? (our addition)

        worker_online is True if a worker was seen within the last 60 s. If it's
        False, queued runs won't start until a worker is running.
        """
        seen = store.last_worker_seen()
        cutoff = _iso(datetime.now(timezone.utc) - STALE_AFTER)
        return {"status": "ok", "worker_last_seen": seen,
                "worker_online": bool(seen and seen >= cutoff)}

    return app
