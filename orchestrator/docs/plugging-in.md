# Plugging Your Component into the Orchestrator

**For:** Kyle, Jaxon, Arleen and Nyla. **From:** Shashank (orchestrator, C2).
**Time to read:** about 10 minutes. You don't need to know LangGraph.

## 1. The idea in one paragraph

The orchestrator runs the design loop: find evidence → invent molecules → predict their
properties → decide → repeat, then rank the winners. **It doesn't do any chemistry
itself.** It calls your component through a *slot*: a fixed method name with fixed
inputs and outputs (the "contract"). Today every slot holds a **stand-in** that returns
fake but correctly shaped data, so the loop already works end to end (124 tests). When
your real component has the method your slot needs, you name it in a small settings file
and the orchestrator uses it. **Nothing in the orchestrator's code changes.**

```
            objective + run settings
                     │
   ┌─────────────────▼──────────────────┐
   │  retriever.retrieve()       Kyle   │  evidence passages
   │  generator.generate_validate() Jaxon│  new molecules (valid / rejected)
   │  predictor.predict()        Arleen │  6 numbers + uncertainty per pair
   │  gate.decide()              Arleen │  Accept / Revise / Escalate / Stop
   │       └─ Revise → back to generator, up to max_iterations rounds
   │  ranker.rank()              Nyla   │  best-first shortlist
   └────────────────────────────────────┘
```

The exact contracts are in [`orchestrator/interfaces.py`](../interfaces.py), and the
data shapes (Candidate, Prediction, ...) are in [`orchestrator/state.py`](../state.py).
This page summarises them.

## 2. Three steps for everyone

**Step 1: write one class with your slot's method** (section 3 shows yours). It doesn't
inherit from anything; it only needs the right method name, inputs and output. Most
likely it's a thin **adapter**: a few lines that call your existing code or server and
convert the result into our shapes.

**Step 2: name it in a settings file.** Copy `components.example.json` (repo root) to
`components.json` and list only your slot. Every slot you leave out keeps its stand-in.

```json
{
  "generator": {
    "class": "jaxon_matgpt.adapter:MatGPTGenerator",
    "options": {"checkpoint": "/home2/you/matgpt/step500.pt"}
  }
}
```

- `"class"` is `"python.module.path:ClassName"`. The module must be importable from the
  orchestrator's venv: installed there, or on `PYTHONPATH`.
- `"options"` are passed to your class: `MatGPTGenerator(checkpoint="...")`.
- The short form `"generator": "jaxon_matgpt.adapter:MatGPTGenerator"` means no options.
- Keys starting with `_` are ignored, so you can leave notes: `"_note": "..."`.
- `components.json` isn't committed (it's in `.gitignore`), so your local paths stay local.

**Step 3: run the demo with it.**

```powershell
.\.venv-langgraph\Scripts\python.exe -m orchestrator --components components.json
```

The first lines show which class fills each slot (`(REAL)` or `(stand-in)`). If
something is wrong (a typo in a slot name, a module that won't import, a missing
method), it stops at once with a one-line message saying what to fix.

## 3. Your slot

### Kyle: `retriever` (C1, knowledge sources)

```python
class MyRetriever:
    def retrieve(self, objective: str, config: RunConfig) -> list[str]:
        ...
```

- **Gets:** the run's goal in plain English, e.g. "Find a transparent donor for Y6", and
  its settings (`config.target_type`, `config.fixed_partner_smiles`, `config.constraints`).
- **Returns:** a list of text passages (strings) relevant to the goal. An empty list is
  fine if nothing matches.

### Jaxon: `generator` (C3, generate and validate)

```python
class MyGenerator:
    def generate_validate(self, packet: ConstraintPacket) -> GenerationResult:
        ...
```

- **Gets** a `ConstraintPacket`:
  - `target_type`: `"donor"` or `"acceptor"`, the half you invent;
  - `fixed_partner_smiles`: the other half of every pair;
  - `constraints`: the three minimum targets (AVT, PCE, LUE);
  - `candidate_limit`: the maximum number of new molecules to return;
  - `seed`: makes random choices repeatable;
  - `iteration`: which round this is;
  - `parents`: **empty in round 1** (invent from scratch). In later rounds it holds last
    round's "Revise" candidates, each with its prediction, gate decision and the targets it
    missed (`decision.violations`), so you know what to improve.
- **Returns** `GenerationResult(valid=[...], rejected=[...])`, both lists of `Candidate`:
  - fill in `candidate_id`: unique in the run, letters/digits/`-`/`_`, at most 64
    characters, e.g. `"it2-c05"`;
  - fill in `iteration` (= `packet.iteration`) and `generated_smiles`;
  - `parent_candidate_id`: when revising, the parent's ID (this is the family tree D1
    asks for); `None` in round 1;
  - for rejected molecules, `chemistry_violations`: e.g.
    `ChemistryViolation(check_code="invalid_smiles", severity="error", detail="RDKit could not parse it")`.
- **Don't** fill in `donor_smiles` / `acceptor_smiles`: the orchestrator pairs your
  molecule with the fixed partner, re-checks it with RDKit, and removes repeated pairs.

### Arleen: `predictor` (C4) and `gate`

```python
class MyPredictor:
    def predict(self, candidates: list[Candidate]) -> list[Prediction]:
        ...

class MyGate:
    def decide(self, candidates, config, policy, iterations_remain) -> list[Decision]:
        ...
```

**predict**
- Gets valid candidates, with `donor_smiles` and `acceptor_smiles` filled in.
- Returns **exactly one `Prediction` per candidate, in the same order**.
- A successful one: `Prediction(status="ok", values=Values(...), uncertainty=Uncertainty(...), in_domain=True/False)`.
- The six `Values`:
  - `opv_likeness`: 0–1;
  - `donor_homo_eV` and `acceptor_lumo_eV`: in eV, usually negative;
  - `pce_percent`: 0–100, so 8.0 means 8%;
  - `avt_fraction`: 0–1, so 0.70 means 70%;
  - `lue_percent` = `avt_fraction × pce_percent`.
- `Uncertainty` is one standard deviation per value. **`None` means "unknown" and is not
  the same as 0.** The gate treats unknown as untrustworthy and sets the candidate aside
  (Escalate). With an ensemble (several folds), the spread of the folds' predictions is a
  simple uncertainty.
- If one molecule can't be predicted, return `Prediction(status="failed", error="why")`
  for it; the others still go ahead. An out-of-range number (e.g. AVT 1.3) is also
  treated as failed.

**decide**
- Gets only the candidates whose prediction succeeded.
- Returns one `Decision` per candidate, in the same order:
  - `outcome`: `"Accept"`, `"Revise"`, `"Escalate"` or `"Stop"`;
  - `rationale`: one sentence;
  - `risk_flags`: from `OUT_OF_DOMAIN`, `HIGH_UNCERTAINTY`, `UNCERTAINTY_UNAVAILABLE`,
    `CONSTRAINT_VIOLATION`;
  - `violations`: `ThresholdViolation(field, actual, minimum, unit)` for each missed target.
- `iterations_remain` tells you whether a miss should be `"Revise"` (another round is
  allowed) or `"Stop"` (D2).
- `policy` holds the approved limits: `opv_min` and `uncertainty_max_by_target`.
- Our placeholder gate in [`gate.py`](../gate.py) follows D2's rules and is a working
  example to start from.

### Nyla: `ranker` (C5) and the web API

```python
class MyRanker:
    def rank(self, accepted: list[Candidate]) -> list[Candidate]:
        ...
```

- Gets the accepted candidates. Returns them **best first**, with repeated pairs removed.
- **The dashboard doesn't import our code at all.** It talks to the web API:
  - start the API with `python -m orchestrator serve --db runs` (port 8100), and the
    worker that runs the queued runs with `python -m orchestrator worker --db runs --components components.json`;
  - every request needs the header `Authorization: Bearer <token>`. The token is the
    `ORCHESTRATOR_API_TOKEN` environment variable on the machine running the API;
  - every POST also needs an `Idempotency-Key: <a new UUID>` header. Sending the same
    request twice with the same key creates only one run.

| Request | What it does |
|---|---|
| `POST /api/v1/runs` | start a run (body: constraints, target_type, fixed_partner_smiles, ...) |
| `GET /api/v1/runs` | list runs |
| `GET /api/v1/runs/{id}` | one run's status |
| `GET /api/v1/runs/{id}/events` | the audit log (progress, retries, failures) |
| `GET /api/v1/runs/{id}/shortlist` | the ranked shortlist (completed runs) |
| `GET /api/v1/runs/{id}/report` | the full report: shortlist, set-aside, near misses, rejections |
| `POST /api/v1/runs/{id}/cancel` | ask a run to stop |
| `GET /api/v1/health` | is the API up? |

**Human reviews** (added 2026-12-02). These requests also need an `X-Reviewer: <name>`
header saying who is acting (optional for feedback):

| Request | What it does |
|---|---|
| `POST /api/v1/runs/{id}/handoffs` | send a shortlisted or set-aside candidate to DFT or the lab. Body: `{"candidate_id": "it1-c02", "destination": "DFT"}` (or `"LAB"`) |
| `POST /api/v1/handoffs/{id}/acknowledgements` | DFT/lab confirm they received it. Body: `{}` |
| `POST /api/v1/handoffs/{id}/feedback` | send results back. Body: `{"source_id": "...", "measurements": [{"property", "value", "unit", "conditions", "source_ref"}]}` (1–100 measurements) |
| `GET /api/v1/handoffs/{id}`, `GET /api/v1/feedback/{id}` | read one back |
| `POST /api/v1/runs/{id}/reviews` | decline a candidate. Body: `{"candidate_id": "...", "verdict": "declined", "reason_code": "...", "note": "..."}`. Reason codes: `LOW_CONFIDENCE_IN_MODEL`, `NOT_NOVEL`, `SYNTHESIS_CONCERN`, `SAFETY_CONCERN`, `OUT_OF_SCOPE`, `OTHER` |
| `GET /api/v1/runs/{id}/handoffs`, `GET /api/v1/runs/{id}/reviews` | a run's handoffs and declines (also in the report) |

| `POST /api/v1/handoffs/{id}/close` | results are in, the follow-up is done. Body: `{}` (added 2026-12-03) |
| `POST /api/v1/handoffs/{id}/cancel` | call it off before any results. Body: `{"note": "..."}`, note optional (added 2026-12-03) |

A candidate is either handed off or declined, not both (409). Cancelling a handoff
frees the candidate again. Handoff states follow D2: `requested → acknowledged →
results_received → closed`; `requested` or `acknowledged` can become `cancelled`.

The interactive docs, where you can try each request, are at `http://127.0.0.1:8100/docs`
while the API runs.

## 4. When something goes wrong in your component

| Situation | What to do | What the orchestrator does |
|---|---|---|
| A **temporary** problem (server busy, network hiccup, GPU briefly out of memory) | `raise TemporaryToolError("why")` (from `orchestrator.interfaces`); timeouts and connection errors count too | Retries up to 3 times in total (waits 1 s, then 2 s), and logs each retry |
| Your **whole service is down** | **Raise an error. Don't return empty lists**, because empty would look like "no molecules found" | Records the run as failed, with the reason in the audit log |
| **One molecule** is bad | Generator: put it in `rejected` with a `chemistry_violation`. Predictor: `status="failed"` for that one | Carries on with the rest (but if *every* prediction in a round fails, the run fails with `ALL_PREDICTIONS_FAILED`) |
| A bug, or invalid input | Let the error happen | Not retried (it would fail the same way again); the run fails with the message |

## 5. Practical notes

- **Python 3.10.** The orchestrator's venv is `.venv-langgraph`. If your code needs other
  packages, or a GPU on the cluster, the cleanest adapter **calls your code over HTTP**
  (your model runs as its own small server, in its own venv). The adapter then needs only
  `urllib` or `requests`. Raise `TemporaryToolError` on a 503 or a timeout.
- **Test your class alone first.** Create it in Python and call its method once, for
  example with Y6 as the fixed partner. Then run the demo with `--components`.
- **Stand-ins stay available.** Remove your slot from `components.json` to get the
  stand-in back, e.g. to check whether a problem is in your component or in the loop.
- **Questions:** ask Shashank. Contract questions are also tracked in
  [`spec-alignment.md`](spec-alignment.md).
