"""Retrying tool calls (item 6), following D2's "RetryHandler" rules.

WHAT THIS FILE IS
-----------------
Every call the orchestrator makes to a tool (retriever, generator, predictor,
gate, ranker) goes through call_with_retry(). The rules (D2, decisions Q1/Q2
of 2026-11-10):

  - at most 3 ATTEMPTS in total
  - between attempts, wait 1 s, then 2 s, each plus a random 0-0.25 s
    ("jitter", so that many callers retrying at once don't all hit a busy
    server at exactly the same moment)
  - retry ONLY TEMPORARY errors: TemporaryToolError (interfaces.py),
    TimeoutError and ConnectionError
  - any other error is PERMANENT: no retry; it fails straight away
  - every failed attempt is REPORTED (for the audit log), and so is a success
    that needed retries

What the caller sees when it doesn't work out:
  RetriesExhausted - a temporary error happened on all 3 attempts
                     -> the run fails with code DEPENDENCY_UNAVAILABLE
  ToolFailed       - a permanent error (no retry)
                     -> the run fails with code TOOL_ERROR

Example:
    predictions = call_with_retry("predictor", lambda: tools.predictor.predict(batch))
`lambda: ...` packs the call into a little function so call_with_retry can run
it again on each attempt.

DEADLINES (D2: one generation or prediction call may take at most 120 s;
decision 2026-12-03). call_with_retry(..., deadline=120) runs each attempt in a
background THREAD (a second line of work inside the same program) and stops
WAITING for it after 120 s. That attempt then counts as a TimeoutError, a
temporary error, so it is retried like any other.
The catch: Python can't forcibly stop a running call. The abandoned attempt
keeps running in the background until it finishes by itself, and its answer is
thrown away. That's acceptable because a hung tool would otherwise hang the
whole run; it does mean a stuck GPU job may keep the GPU busy for a while.
"""

# logging: writes diagnostic messages to the operational log (see logs.py).
import logging

# random: the jitter. time.sleep: waiting between attempts.
import random
# threading: runs a call in a background thread, so we can stop waiting for it.
import threading
import time
from typing import Callable, Optional, TypeVar

from .interfaces import TemporaryToolError

# The rules from D2.
MAX_ATTEMPTS = 3  # attempts in total (the first try + 2 retries)
DELAYS = (1.0, 2.0)  # seconds to wait after attempt 1 and after attempt 2
JITTER = 0.25  # up to this many extra random seconds per wait

# The error types that mean "temporary, try again". A tuple, so `except` can
# catch any of them at once.
TEMPORARY_ERRORS = (TemporaryToolError, TimeoutError, ConnectionError)

log = logging.getLogger("orchestrator.retry")  # this file's channel in the operational log

# T = "whatever type the tool returns". Lets type hints say "call_with_retry
# returns the same type as the function it calls".
T = TypeVar("T")

# What the reporting callback receives: (tool name, attempt number, result code,
# the error or None). Result codes: "temporary_error", "permanent_error",
# "succeeded_after_retry".
AttemptReport = Callable[[str, int, str, Optional[BaseException]], None]


class RetriesExhausted(Exception):
    """A tool kept failing TEMPORARILY: all attempts used. The run fails (DEPENDENCY_UNAVAILABLE)."""

    def __init__(self, tool: str, attempts: int, last_error: BaseException):
        super().__init__(f"{tool} still failing after {attempts} attempts: "
                         f"{type(last_error).__name__}: {last_error}")
        self.tool, self.attempts, self.last_error = tool, attempts, last_error


class ToolFailed(Exception):
    """A tool failed PERMANENTLY (not retried). The run fails (TOOL_ERROR)."""

    def __init__(self, tool: str, error: BaseException):
        super().__init__(f"{tool} failed: {type(error).__name__}: {error}")
        self.tool, self.error = tool, error


class DeadlineExceeded(TimeoutError):
    """One attempt took longer than its deadline (D2: 120 s).

    It's a kind of TimeoutError, so call_with_retry treats it as TEMPORARY and retries.
    """

    def __init__(self, seconds: float):
        super().__init__(f"no answer within the {seconds:g} s deadline")
        self.seconds = seconds


def call_with_deadline(call: Callable[[], T], seconds: float) -> T:
    """Run `call()` but stop waiting after `seconds`. Returns what `call()` returns.

    Raises DeadlineExceeded if it hasn't finished in time, or the call's own
    error if it failed in time. See DEADLINES at the top of this file.
    """
    # The background thread puts its outcome here; a dictionary because the inner
    # function can't assign to the outer function's plain variables.
    outcome: dict = {}

    def run() -> None:
        try:
            outcome["result"] = call()
        except BaseException as error:  # pass ANY error back to the waiting caller
            outcome["error"] = error

    # daemon=True: if the program exits, it doesn't wait for an abandoned thread.
    worker = threading.Thread(target=run, name="tool-call", daemon=True)
    worker.start()
    worker.join(seconds)  # wait for it to finish, but at most `seconds`
    if worker.is_alive():  # still running: give up waiting (it carries on in the background)
        raise DeadlineExceeded(seconds)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def call_with_retry(tool: str, call: Callable[[], T], *,
                    report: Optional[AttemptReport] = None,
                    sleep: Callable[[float], None] = time.sleep,
                    rng: Callable[[], float] = random.random,
                    deadline: Optional[float] = None) -> T:
    """Run `call()`, retrying temporary errors by D2's rules. Returns what `call()` returns.

    Parameters:
        tool     - the tool's name, for messages and the audit log ("generator", ...)
        call     - a function with no arguments that does the actual tool call
        report   - optional function told about every failed attempt (and a late
                   success); the graph uses it to write audit events
        sleep    - the waiting function. Tests pass one that doesn't really wait.
        rng      - random number source (0-1) for the jitter. Tests pass a fixed one.
        deadline - optional: the most seconds ONE attempt may take (see DEADLINES
                   at the top). None = wait as long as it takes.

    Raises RetriesExhausted or ToolFailed (see the top of this file).
    """
    def tell(attempt: int, result_code: str, error: Optional[BaseException]) -> None:
        if report is not None:
            report(tool, attempt, result_code, error)

    for attempt in range(1, MAX_ATTEMPTS + 1):  # attempt = 1, 2, 3
        try:
            result = call() if deadline is None else call_with_deadline(call, deadline)
        except TEMPORARY_ERRORS as error:
            tell(attempt, "temporary_error", error)
            if attempt == MAX_ATTEMPTS:
                log.error("%s: temporary error on final attempt %d: %s", tool, attempt, type(error).__name__)
                raise RetriesExhausted(tool, attempt, error) from error
            wait = DELAYS[attempt - 1] + rng() * JITTER
            log.warning("%s: temporary error on attempt %d (%s); retrying in %.2f s",
                        tool, attempt, type(error).__name__, wait)
            sleep(wait)
            continue  # go round the loop: the next attempt
        except Exception as error:  # anything else is permanent
            tell(attempt, "permanent_error", error)
            log.error("%s: permanent error on attempt %d: %s", tool, attempt, type(error).__name__)
            raise ToolFailed(tool, error) from error
        if attempt > 1:
            tell(attempt, "succeeded_after_retry", None)
            log.info("%s: succeeded on attempt %d", tool, attempt)
        return result
