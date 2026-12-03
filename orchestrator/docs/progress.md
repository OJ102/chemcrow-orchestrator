# Progress Log

A dated record of what we're doing on the orchestrator, why, and what's
next. Newest entries go at the top of the **Log** section.

## Team

| # | Name | Role | Connects to the orchestrator via |
|---|---|---|---|
| S1 | Kyle Russell | Data & Knowledge Pipeline: OPV2D, spectral data, RAG corpus, experiment data model | `Retriever` |
| S2 | Shashank Sathiyanarayanan | LangGraph Orchestration: workflow graph, state machine, tool routing, checkpoints | owns this package |
| S3 | Jaxon Polo | Candidate Generation & Validation: MatGPT wrapper, RDKit filters, diversity, novelty, refinement logic | `CandidateGenerator` |
| S4 | Arleen Monteiro | Chemprop & Scoring: property prediction, uncertainty, AVT/LUE ranking, Pareto scoring | `PropertyPredictor` |
| S5 | Nyla Spencer | Evaluation, Dashboard & Feedback: benchmarking, UI, reports, lab-feedback ingestion, final demo | starts runs / shows results |

## Where things stand (2026-10-26)

| Area | Status |
|---|---|
| Loop follows D1 shapes and D2 behaviour (step 1) | ✅ Done |
| Save runs to disk + resume after a crash (item 4) | ✅ Done (2026-11-06), 35 tests pass |
| Gate and ranker | ✅ Placeholders following D2 (Arleen's/Nyla's real ones plug into their slots) |
| Escalate = set aside (no pause) | ✅ Done |
| Near misses kept and ranked (NM-1..NM-4) | ✅ Done |
| Chemistry check | 🟡 Our `validate` safety net (RDKit validity + repeated pairs) until Jaxon's C3 validation exists |
| Web API + separate worker program (item 5) | ✅ Done (2026-11-10), 63 tests pass |
| Retries, failure handling, audit log (item 6) | ✅ Done (2026-11-10), 82 tests pass |
| SynSpace / ModifyMol testing | ✅ Done (2026-11-10): not suitable as a general near-miss repair tool (see log) |
| MCP server | ✖ Dropped (advisor, 2026-11-06) |
| Bounded, diverse near-miss archive | ⬜ Waiting on Jaxon's similarity measure |
| Structured repair instructions | 🟡 Parents carry machine-readable violations; the rest waits on Jaxon |
| Real retriever / generator / predictor | ⬜ Fakes (Kyle, Jaxon, Arleen) |
| LLM anywhere in the graph (objective → constraints) | ⬜ Later (end goal of Q4) |

## Project context: Chemprop vs CycleChemist

From the sponsor PDF ("CAPSTONE Simplified Architecture" slide): Phase 1
uses **one Chemprop model** (Student 4) as the single prediction path. It
replaces CycleChemist's specialist predictors (OPVC, MOE², P³) and makes
Graphormer and DimeNet++ unnecessary. **MatGPT stays** as the generator
(Student 3). Spectral/DFT models, toxicity and retrosynthesis remain separate
validation tools, mostly for final candidates. Chemprop only covers a
property if it is trained with labels for it (e.g. AVT/absorption).

For the orchestrator: `PropertyPredictor.predict(candidates)` (a batch of
donor+acceptor pairs) maps onto Chemprop's multicomponent (pair) mode.
Uncertainty comes from Chemprop's uncertainty methods.

**Unresolved:** does MatGPT's RL reward (`finetune.py`, currently P³ × OPVC)
also switch to Chemprop? If not, the generator optimises against different
predictions than our gate judges by. Ask Om / Dr. Rezayat.

## Known issues (in our own code)

The five issues found on 2026-10-13 have all been handled. Q1–Q5 below record how:
1. ~~"Improvement" counts failed molecules~~ → replaced by formula NM-4 (near-miss progress), used only by the optional `patience`.
2. ~~Unapproved escalations vanish~~ → escalate no longer pauses. Escalated candidates are kept in the `escalated` pile for DFT/lab handoff.
3. Reusing a `thread_id` mixes runs → `run_id` = `thread_id`, and every run gets a fresh UUID. A defensive check is optional, for the API step.
4. `evidence` is collected but never used → still true; deliberately deferred (Q4).
5. ~~The stub generator ignores feedback~~ → it now revises the parents with local edits. The real approach depends on Jaxon's answer.

## Open design questions

- **Revision with MatGPT** (waiting on Jaxon): how the real generator uses parents and structured repair instructions.
- **Chemprop outputs** (waiting on Arleen): all six D1 values with per-value uncertainty? Especially AVT.
- **Where the tools run** (waiting on Jaxon/Arleen): GPU server vs local; HTTP vs Python import.
- **`target_type` / `fixed_partner_smiles` in `POST /runs`** (team): D1 has no field for them.
- **Where an LLM fits**: objective → constraints is the agreed end goal.

## Decisions on the known issues (2026-10-15)

| # | Issue | Decision | Status |
|---|---|---|---|
| Q1 | What counts as progress / near misses | Molecules that fail the rules must not count as a "new best". 2026-10-23, **advisor (Dr. Rezayat): keep near misses**. See "Advisor guidance on near misses" below. | Decided; design next |
| Q2 | Declined escalations vanish | Declines come back as a **report with the reason** they were declined, so that reason can drive improvement (feedback). 2026-10-22: the reason is **both** a code from a fixed list (machine-readable, can become feedback) **and** an optional free-text note (for humans). Per Nyla, the reason is required. The list of reason codes is still to be defined (check C3). | To implement |
| Q3 | Reusing a thread_id mixes runs | Nyla (2026-10-22): use the **D1 `run_id` (random UUIDv4) as the LangGraph `thread_id`**, so there is one ID per run. Every run starts through `POST /runs`, which creates a fresh run_id, so accidental reuse shouldn't happen. A defensive check is optional. | Mostly resolved |
| Q4 | Evidence unused | Deferred: finish the graph first. **End goal: use evidence to turn the user's objective into constraints** (PDF step 1). | Later |
| Q5 | Generator ignores feedback | Shashank will ask **Jaxon Polo (S3)** (MatGPT owner) how the real generator can take feedback. | Waiting on S3 |

## Future architecture: MCP (Model Context Protocol)

**Decision (2026-10-15, Shashank):** MCP is not needed for the capstone graph,
but **will be needed later**. ChemCrow alone has 19 tools (see
`chemcrow/agents/tools.py`), and MatGPT, Chemprop, AiZynthFinder and others
will join them. At that size, an LLM agent choosing among many tools
needs a standard tool interface.

Extra reason it fits this repo: the tools live in **incompatible Python
environments**. ChemCrow's tools need the old LangChain (`.venv-chemcrow`), and
AiZynthFinder needs its own env. An MCP server runs *inside* each tool's own
environment and talks to the orchestrator over a connection, so nothing
has to be imported across venvs.

**What this means now:** keep tool access behind `interfaces.py`. Later,
an MCP-backed implementation can be plugged into the same slots without
rewriting the graph.

## Advisor guidance on near misses (Dr. Rezayat, 2026-10-23)

A "near miss" is a candidate that narrowly failed one or more thresholds.

| # | Guidance | Plain meaning | Likely owner | In D2 already? |
|---|---|---|---|---|
| A1 | Log every candidate | Nothing is ever thrown away from the record | C2 (Shashank) + G4 audit | Yes (history, audit) |
| A2 | Keep a **bounded, chemically diverse active near-miss archive** | A size-limited "working set" of the most promising near misses to revise from, without many near-identical molecules in it | C2 state (Shashank); diversity measure from C3 (Jaxon) | No |
| A3 | Rank near misses by **uncertainty-aware normalized constraint violations + Pareto dominance**, not a weighted score | Measure *how far* each one is from passing (as a fraction of the threshold, and relative to the prediction's uncertainty), then compare using Pareto ("better on every count"), never by adding up weighted scores | Gate/ranking (Arleen/Nyla) | Partly (R8 rejects weighted scores) |
| A4 | **Diagnose the repair route**: the molecule, its partner, or the device/process conditions | Work out *what* should change to fix the failure | Gate (Arleen) + ChemE input | No |
| A5 | **Escalate borderline candidates** to higher-fidelity evaluation (e.g. human expert Dr. Hendsbee, Brilliant Matters) | If a molecule is so close to the line that the uncertainty could flip pass/fail, ask an expert instead of guessing | Gate policy (Arleen) | Partly (escalate exists, but not for borderline fails) |
| A6 | **Never retrain predictors on their own predictions** | Only real measurements (DFT/lab) may become training data. Chemprop scores are not ground truth; training on them reinforces the model's errors and invites "reward hacking" | C1 ingest (Kyle) + C4 (Arleen) | Yes (NFR07, Feedback validation) |
| A7 | Send MatGPT **structured repair instructions**: preserve strengths, change one partner at a time, prefer local chemically meaningful edits, avoid repeating failed edits | The revision request says *what to keep*, *what to change*, *how small the change is*, and *what was already tried* | C2 builds the packet (Shashank); C3 consumes it (Jaxon) | No (ConstraintPacket has parents only) |
| A8 | The gate must return **machine-readable feedback**, not just "AVT failed" | Structured data (field, actual, minimum, shortfall, uncertainty, suggested repair route) instead of a sentence | Gate (Arleen) | Partly (D1 Violation has field/actual/minimum/unit) |

These go **beyond D2**, so the team must agree on spec updates (Arleen's gate
output, Jaxon's input packet, Kyle's ingest rule). Adding *optional response
fields* is not on D1's breaking-change list; adding enum values is.

## Team specs

D0, D1 and D2 were shared on 2026-10-22. "C3" means Component 3 (Generate
and Validate), not a document. **The full spec-vs-code comparison is in
[spec-alignment.md](spec-alignment.md).** The current code differs from the
spec in many places and must be reshaped before real tools are connected.

## Log

### 2026-12-03: Handoff close/cancel + enforced 120 s deadlines

Two of the orchestrator's own unfinished spec items, done before Om's checkpoint work.
- **Closing and cancelling a handoff** (D2's last lifecycle steps; D2 names no
  endpoints, so we chose two, like `POST /runs/{id}/cancel`):
  - `POST /handoffs/{id}/close`, body `{}`: `results_received` → `closed`. No more
    feedback is accepted after that.
  - `POST /handoffs/{id}/cancel`, body `{"note": "..."}` (note optional):
    `requested` or `acknowledged` → `cancelled`. The candidate is then free to be
    handed off again or declined.
  - Anything else → `409 INVALID_STATE`; ending is final. Both need `X-Reviewer`.
  - Storage: `RunStore.end_handoff`. New columns `ended_by` and `end_note`, added
    automatically to a `runs.db` from 2026-12-02. Audit events `handoff_closed` and
    `handoff_cancelled`; the note is never audited.
- **Deadlines enforced** (replaces decision Q3's "leave it to each tool"):
  - Each generator or predictor attempt runs in a background thread. After
    `Policy.deadlines_seconds` (120 s each) we stop waiting.
  - The late attempt counts as a `TimeoutError` (`DeadlineExceeded`). It's
    retried like other temporary errors, and if all 3 attempts are late the run
    fails `DEPENDENCY_UNAVAILABLE`.
  - Code: `retry.call_with_deadline`, `call_with_retry(..., deadline=)`, and
    `graph.call_tool`.
  - Limit: Python can't kill a running call, so an abandoned attempt keeps going
    in the background until it finishes. Tools should still set their own timeouts.
- Tests: 113 → **124 passed** (6 in `test_reviews.py`, 5 in `test_retry.py`).
- **Decided (Shashank, 2026-12-03): we are NOT building fencing tokens for
  several workers.** We run one worker, so there's nothing for them to protect
  against. If we ever want several workers at once, build them then.
- Still not ours to finish alone: G1 roles (team call) and the parts that wait
  on teammates.

### 2026-12-02 (evening): Kyle's molecule file v3
- Same file name and rows (4,023). `canonical_smiles` is now two columns:
  `canonical_smiles_stereo` and `canonical_smiles_nonstereo`. `role_note` is still empty.
- Checks: every structure parses; Y6 4/4,103 and L8-BO 4/2,238 → acceptor; D18 → donor.
  Kyle's stereo-free column matches our rule (`isomericSmiles=False`) for all but one
  molecule (PBDTTFTQ-DO: the same molecule, spelled differently by another RDKit version).
- **37 groups (75 rows) share one stereo-free SMILES**: the column was added but these rows
  weren't merged. None disagree on primary_role.
- `cluster/opv_tools.py`: reads either column layout; merges rows with the same name and
  the same stereo-free structure (counts added; the key is Kyle's stereo-free column).
  3,517 names; ITIC → 1,382 acceptor pairs, EH-IDTBR → 67.
- Uploaded to the cluster (v2 and the old tools file kept as backups) and tested there.
- **Found and fixed a slow start:** loading took ~228 s (already with v2). RDKit's
  aromaticity step takes 210 s on FTPDI3 alone (522 atoms, huge fused rings). Molecules
  over 300 atoms (10) now use the simpler MDL aromaticity method → load ~5.5 s. Other
  molecules are unchanged.
- Still open for Kyle: the 37 groups, 128 nameless rows, 13 ties without a note, 44
  mixed-role molecules.

### 2026-12-02 (later): Human reviews: handoffs, feedback, declines
- Built D2's C5 handoff/feedback endpoints in our API, exactly as D2 specifies
  (paths, bodies, 201/200/202, 404/409/422). C5 is Nyla's component, but her dashboard
  talks to our single API, so Shashank decided to build them now and tell Nyla.
- **Decisions (Shashank, 2026-12-02):**
  - declines are a **separate review record** (`POST /runs/{id}/reviews`, verdict
    "declined", required reason code + optional note; follows Q2 of 2026-10-22).
    Starting reason codes: LOW_CONFIDENCE_IN_MODEL, NOT_NOVEL, SYNTHESIS_CONCERN,
    SAFETY_CONCERN, OUT_OF_SCOPE, OTHER (`state.DeclineReason`);
  - the reviewer's name comes in an **`X-Reviewer` header** (required for handoffs,
    acknowledgements and declines; optional for feedback) until real accounts (G1) exist.
- Rules: only shortlisted (completed run) or escalated candidates can be handed off; a
  candidate is handed off **or** declined, not both; feedback needs an acknowledged
  handoff and a new `source_id` each time.
- Storage: tables `handoffs`, `feedback`, `reviews` in runs.db; each change saved with its
  idempotency receipt and audit event in one transaction. `storage.py` now uses
  `from __future__ import annotations` (RunStore's `list` method hid the `list` type).
- The report now includes `handoffs` and `reviews`.
- Not built: feedback validation and publishing into a knowledge snapshot (Kyle's C1),
  checking units against C1's dictionary, closing or cancelling a handoff.
- Tests: 99 → **113 passed** (`tests/test_reviews.py`, 14 new).

### 2026-12-02: Team decisions 6–9 adopted and built
- The write-up was posted on Discord (2026-11-30). Kyle agreed with decision 8, and nobody
  objected to the rest, so all four recommendations are adopted.
- **6:** `target_type` + `fixed_partner_smiles` stay **required** in `POST /runs` (they already
  were). Comments now say "decided"; a new test checks that leaving either out → 422.
- **7:** `graph.py` `_next_move`: hitting the round limit or running out of patience now ends
  **`completed`** (it was `stopped`), so the API gives the shortlist. Only a cancel or the
  policy time budget → `stopped`. `stop_reason` is unchanged and still says which rule
  ended the run. The demo now prints `status: completed (iteration budget (3) exhausted)`.
- **8:** new `state.match_smiles()` = canonical SMILES **without stereo marks**
  (`isomericSmiles=False`). `Candidate.pair_key` uses it, so `validate` and the gate treat
  pairs that differ only in `@` `/` `\` as duplicates. Stored and reported SMILES keep their
  marks. Kyle will send v3 of his CSV with both forms in two labelled columns.
- **9:** no code change. `policies.py` notes the process: Arleen proposes limits from
  measured error, the team approves them as `v1`; blocked on PCE folds 2–5 from Om.
- Tests: 94 → **99 passed** (5 new; 8 existing asserts changed `stopped` → `completed`).
- Docs updated: README, running.md, code-guide.md, spec-alignment.md, plugging-in.md, HANDOFF.

### 2026-11-28: Kyle's new molecule file (Y6 fixed) + two agent fixes
- **Kyle found the cause of the Y6 label:** Y6 appears as both a donor and an acceptor,
  and his de-duplication kept whichever came first.
- **What we suggested:** one row per molecule with pair counts per role and a
  `primary_role` decided by the counts; review by hand only the mixed ones.
- **His new file** `molecule_summary_with_ids.csv` does this.
- **Quality check:**
  - 4,023 rows; all SMILES read in RDKit; `primary_role` always matches the counts;
  - 88 molecules are used in both roles, 44 of them with the minority role over 20%;
  - 13 exact ties were given to "donor" without a note;
  - 129 names label 2–4 different structures, and 128 rows have no name.

  All of this was passed back to Kyle.
- **`cluster/opv_tools.py` reads the new file** (the old one is a fallback):
  - a repeated name maps to its most-used row;
  - nameless rows are skipped;
  - `find_molecule` returns both counts.
- **Fixes found while re-running:**
  - `agent.run_tool` no longer reports a JSON error inside a tool as "Bad arguments";
  - Wikipedia is retried up to 3 times.
- **Results:**
  - external **103/104** (Y6 case 4/4, was 0/4);
  - boundary **91/92**;
  - ours **249/252**; after the fixes, the Wikipedia cases pass, and `cmp-2` (all tools,
    thinking off) still uses python_repl for a subtraction, left as is.
- Report: `cluster/eval/results/2026-11-28-new-data-summary.md`.

### 2026-11-27: Stand-in/real switch + plug-in guide for the team
- Eval work committed and pushed (`10266dd`).
- **New `orchestrator/components.py`** (the start of G3, Configuration):
  - a JSON file (`--components FILE`, for the demo and the worker) names the class for
    each slot as `"module:Class"`, with optional `"options"` passed to it;
  - slots left out keep their stand-in, and no file = all stand-ins (the old behaviour);
  - each class is checked for its contract method when it's loaded, so typos fail at
    once with a clear message;
  - it's JSON, not TOML, because Python 3.10 has no built-in TOML reader;
  - `components.example.json` is committed, while `components.json` is gitignored (local paths).
- The programs print which class fills each slot, `(REAL)` or `(stand-in)`.
- 12 new tests: **94 pass**.
- **New `docs/plugging-in.md`:** a one-page guide for Kyle, Jaxon, Arleen and Nyla
  (their method, inputs and outputs, error rules, the settings file, the API for the
  dashboard).
- Drafted messages to Kyle (Y6/L8-BO labels) and Jaxon (SynSpace result).

### 2026-11-27: Om's checkpoint package reviewed; next plan
- Tool calling is left as is (about 1% real errors); no distillation.
- Om's zip contains the team's trained models (MatGPT prior + one RL agent, MOE2 encoder,
  P3 PCE fold 1, spectral AVT ensemble + calibration, OPV classifier, Tox21 toxicity) and
  a MANIFEST. It has **no code**, so we need the CycleChemist repo to load the files.
- Each file maps onto a slot in our contracts (generator, predictor values, safety). The
  full mapping and plan are in HANDOFF §7 item 2b.
- Open questions for Om:
  - which RL run is the production model;
  - PCE folds 2–5 (needed for uncertainty);
  - access to the code.
- Checked the cluster (read-only): the manifest's `/home3/jadhavor/OPV` is gone. Om's
  home is now `/home2/jadhavor`, which isn't readable by other users, so the code has to
  come from Om.

### 2026-11-26: "Stop when you have enough" fix + re-run of all three eval sets
- **Problem:** after a broad Wikipedia page or an unavailable tool, the model kept trying
  look-alike tools (WebSearch/LiteratureSearch; the other reaction tool).
- **Fix:**
  - rule 7 in `SYSTEM_PROMPT` (once a tool has given enough, answer; don't swap to look-alike tools);
  - the mock reply now says "Answer with what you have, and say that this tool was
    unavailable" (it used to say "Use another tool").
- **Results (sets run one after the other), before → after:**
  - offline 7/7 → 7/7;
  - boundary 86/92 → **91/92**;
  - ours 250/252 → **252/252**;
  - external 94/104 → **99/104** (the remaining misses: Y6 data label ×4, one strict argument check).
- **Also faster:** 2.2 model calls per question instead of 2.9; our set took 825 s instead of 1277 s.
- **Caveat:** single runs, and the rules were tuned on these cases, so a fresh held-out set is the honest next test.
- Report: `cluster/eval_boundary/results/2026-11-26-stop-rule-summary.md`.

### 2026-11-25: Third eval set ("boundary", 23 cases)
- Shashank supplied 23 cases in a third format (expected / acceptable / forbidden tools,
  expected router groups). They are saved in `cluster/eval_boundary/` with their own
  runner, `run_boundary.py`, which reuses the agent and the 4 setups. Router groups are
  reported but don't decide pass/fail.
- **Result: 86/92 (93%).** The expected tools were called in all 92 runs; the router picked every
  expected group; the tool-border pairs, asking the user, chaining and error recovery all passed.
- **All 6 failures are one habit:** after a broad or unavailable result, the model also tries a
  related tool (Wikipedia, then WebSearch/LiteratureSearch, in all 4 setups; one reaction
  tool, then the other). The external set showed the same habit. Possible fix (not
  applied): mock reply "Answer with what you have" + a "stop when you have enough" rule.
- Report: `cluster/eval_boundary/results/2026-11-25-summary.md`.

### 2026-11-24: No-guess rule + re-run of both eval sets
- **The problem (from 2026-11-23):** asked about "the compound we discussed earlier",
  the model asked the user, got no answer, and then guessed a molecule.
- **Fix 1:** added rule 6 to `SYSTEM_PROMPT` in `cluster/agent.py`: ask with the Human
  tool, and if there's still no answer, say what's needed instead of guessing.
  - The first wording (without "with the Human tool") made the model ask in plain text
    and fail `hum-1` once. Naming the tool fixed it.
- **Fix 2:** the mock Human reply is now a neutral "No answer from the user." (it used
  to say "use your best judgement", which invited guessing).
- **Results:**
  - Offline tests: 7/7.
  - `missing-molecule`: 4/4 setups (was 2/4). `hum-*`: 12/12.
  - Full re-run, the sets run one after the other: ours **250/252**, with both router setups at 100%; external **94/104**.
- **The remaining misses are not caused by the rule.** Each failed run still gave a
  correct answer and was marked down for its route: trying the other reaction tool when
  one was unavailable, k=10 instead of k=2, or an extra SafetySummary. Y6's label explains 4 more.
  The model samples (temperature 0.7), so borderline cases flip between runs.
- Reports: `cluster/eval/results/2026-11-24-no-guess-rule.md` and `cluster/eval_ext/results/2026-11-24-summary.md`.

### 2026-11-23: External eval set (zip) + repeat of our eval
- Shashank supplied `chemcrow_agent_evals.zip`: 26 stricter live cases (exact
  arguments, forbidden tools, router groups, follow-up chaining, answer
  wording), its own runner (real SafetySummary), and 7 offline tests of
  `agent.py`. Placed in `cluster/eval_ext/` (its `cases.json` would have
  overwritten ours).
- **Offline tests 7/7 pass. Live: 97/104 (93%).** Our 63 cases repeated: 100%
  in all 4 setups again.
- External failures examined: Y6 labelled donor in Kyle's data (3; the model
  reported the data, once flagging the conflict), SafetySummary 360 s timeout on a
  shared GPU (1), **guessing a molecule after the user didn't answer the
  clarification (2, the only real model mistake)**, strict "forbidden fallback"
  rule (1). Summary: `cluster/eval_ext/results/2026-11-23-summary.md`.
- Proposed: a no-guess rule in the system prompt + a neutral mock Human reply,
  then re-run.

### 2026-11-20 (later): 4 fixes, eval re-run: 100%
- Fixes (Shashank: "fix and re-run"): (1) placeholder tools not offered
  (`CustomTool`; `--with-placeholders` to restore); (2) anti-loop: unavailable
  tools and exact repeat calls aren't run again; (3) one retry when the final
  answer is empty; (4) OPV names in the question (Kyle's list; a word must
  contain a letter, and SMILES-like words and plain numbers are ignored) force the
  router's `opv` group.
- Re-run ([cluster/eval/results/2026-11-20-after-fixes.md](../../cluster/eval/results/2026-11-20-after-fixes.md)):
  **100% first tool, 100% arguments, 100% task success, 0 unsafe calls in all 4
  setups (252/252).** Router + thinking off: 5.7 tools shown, median 7.7 s.
- Caveat: the fixes were tested on the same 63 questions that revealed the
  failures, one run per setup. Next: a fresh, harder held-out question set, and
  repeated runs.

### 2026-11-20: Tool-choice evaluation over all 25 tools (baseline)
- Shashank: evaluate ALL ChemCrow tools (Om's fork), not just the ones that run.
  Decisions: tools that can't run are **listed with mock answers**; Om's work =
  his ChemCrow fork (no tools beyond the 19; `CustomTool` is an empty placeholder).
  I added ModifyMol (real) and Human (mock) from the ChemCrow paper; OPSIN was
  skipped (the cluster has Java, so it's possible later).
- `chemcrow_tools.py`: 25 tools (12 real ChemCrow + ModifyMol + 4 OPV real;
  python_repl, CustomTool, LiteratureSearch, GetMoleculePrice, WebSearch,
  ReactionPredict, ReactionRetrosynthesis, Human as mocks), 9 toolsets, Human
  in every toolset. Demos offer only real tools.
- `eval/cases.json` (63 cases: 46 single, 12 multi, 3 ambiguous, 2 no-tool),
  `run_eval.py` (4 setups, code-based grading, report.md + raw.json).
- **Baseline** ([cluster/eval/results/2026-11-20-baseline.md](../../cluster/eval/results/2026-11-20-baseline.md)):
  first-tool accuracy 97–98%, task success 92–94% in all setups. Thinking
  doubles time with no gain, so default off. The router shows 5.5 tools instead
  of 25, with the same success and 0 unsafe calls.
- Failures: CustomTool tried as a last resort (3); loops on unavailable tools
  ending in an empty answer (6); the router missing OPV names like Y6/ITIC (4);
  strict grading (2). Fixes proposed (see cluster/README.md); a re-run should
  measure them.

### 2026-11-14 (night): ChemCrow's own tools in the tool-calling loop
- Shashank: the model must call ChemCrow's tools too, not just our 4 OPV tools.
  Decisions: **toolsets plus a comparison** (all tools vs small groups chosen by
  a router); **no API keys** for now.
- Cluster: new `~/llm/chemcrow-venv` (Python 3.10 via uv, same versions as the
  laptop's `.venv-chemcrow`, plus `setuptools<81`) with the repo's `chemcrow/`
  installed editable.
- `cluster/chemcrow_tools.py`: 12 ChemCrow tools (python_repl, CustomTool,
  LiteratureSearch and the 4 API-key tools left out) + 4 OPV tools. Names are
  resolved to SMILES in code, CAS conversion is done in code, time limits are set,
  and there are 5 toolsets.
- `cluster/agent.py`: `--tools opv|chemcrow`, `--toolset all|auto|NAME`
  (router = one forced call that can only output valid group names),
  `--compare`, `-i` interactive mode (ChemCrow takes ~3.5 min to load from
  NFS), expected-tool checks; uses Python's built-in HTTP client
  (ChemCrow's venv has the old openai 0.27).
- **Fixed two ChemCrow bugs caused by PubChem API renames** (they broke every
  name lookup and ExplosiveCheck, also for ChemCrow's original agent):
  `IsomericSMILES` → `SMILES` (`chemcrow/utils.py`), `Chemical Safety` →
  `Primary Hazards` (`chemcrow/tools/safety.py`). Both names accepted.
- Results: 5/5 ChemCrow demo questions with the expected tools and 0 errors,
  both with all 16 tools and with the router; OPV demo still 4/4. The router
  costs ~1.5–2 s and its benefit isn't shown on easy questions, so the real
  eval needs harder questions.

### 2026-11-14 (evening): Multi-step tool calling works
- Shashank: feed each tool's result into the next call (sequential tool
  calling), presentable. Decisions: **real tools** over Kyle's molecule list;
  install RDKit + pandas on the cluster.
- `cluster/opv_tools.py`: `find_molecule`, `most_similar`, `properties`,
  `compare`. Tools take **names, not SMILES** (a small model would mistype
  100+-character SMILES), with forgiving name matching and did-you-mean errors.
- `cluster/agent.py`: the loop (max 8 model turns, max 3 tool errors, errors fed
  back with hints, fixed seed, JSON transcript per run).
- Results: all 4 demo questions correct, with chaining (similar → properties of
  each), parallel calls, and error recovery (`IT-4FF` → retried as `IT-4F`).
  Thinking on was about 2× slower with the same results, so default off.
- Fix: installing pandas into the vLLM venv had upgraded numpy past vLLM's
  limit, and transformers 5.23 was also too new. Restored (numpy 2.3.5,
  transformers 5.20.2; `uv pip check` clean). The agent now has its own
  `~/llm/agent-venv`; setup_vllm.sh pins transformers.
- Next: the real tool-choice eval (many questions with expected tool
  sequences) to measure what helps the small model.

### 2026-11-14 (later): Local model served on the GPU cluster
- Decisions (Shashank): **vLLM** (over Ollama; forced tool-call format helps a
  small model, per Om's guidance) and **SSH key login** from the laptop
  (`ssh uc-gpu`; revocable).
- Installed in `~/llm` on `cs-gpu-00`: vLLM 0.33.0, transformers 5.23, torch 2.14;
  model **`Qwen/Qwen3.8-27B`** (BF16, the same model ChemCrow was configured
  for), downloaded in 13 min. GPUs 2 and 4 were free; GPU 0 has another
  user's small job.
- Server: GPU 2 only (GPU 4 left free), port 8200, localhost only, API key,
  32K-token limit, text only, `qwen3_coder` tool parser + `qwen3` reasoning
  parser (the official vLLM recipe's settings). Runs in tmux session `vllm`.
- Smoke test: correct tool and argument in all 3 tool tests (`auto`,
  `required`, thinking on); ~20–27 tokens/s per request.
- Scripts and how-to: `cluster/` ([cluster/README.md](../../cluster/README.md)).
- Next: the tool-choice eval (expected tool per question, a small tool subset,
  fixed sequences in code), comparing thinking on/off and `auto`/`required`.

### 2026-11-14: Next-step order fixed; GPU work started
- **Order corrected (Shashank):** after items 1–6 and the SynSpace test comes
  the **GPU cluster / local model** work. The ChemCrow screens are optional
  and later. (HANDOFF had them the other way round.) Items needing
  teammates' tools wait.
- **Om's guidance:** the local model has relatively few parameters, so it isn't
  very smart; optimize the setup well for it. Plan: constrained/structured tool-call
  output, a very small tool subset per step, fixed sequences in code,
  short prompts with examples, low temperature, capped retries, and let the
  eval measure which of these help.

### 2026-11-10 (latest): Run guide; push access
- **`docs/running.md`** (new): step by step for the tests, demo, saved runs,
  API + worker (with a ready-to-paste `POST /runs` body) and the SynSpace
  check, with real captured output and how to read and explain each line.
  Linked from the README and HANDOFF.
- Shashank now has push access to `OJ102/chemcrow-orchestrator`.

### 2026-11-10 (evening): SynSpace / ModifyMol test on real OPV molecules
**Question:** can SynSpace (`synspace` 1.0.0, MIT; the library behind ChemCrow's
ModifyMol tool) make small, synthesizable variants of our molecules, so we could
use it to "repair" near misses?

**Setup** (decided by Shashank: throwaway venv + mixed sample):
- Installed into a separate `.venv-synspace` (git-ignored), not `.venv-langgraph`.
  No orchestrator code changed.
- 12 molecules from Kyle's `classified_opv_database.csv` (2,308 donors, 1,715
  acceptors): 6 famous ones (Y6, L8-BO, ITIC, IT-4F, PC71BM, D18) plus a small,
  typical and large molecule of each role (10th/50th/90th percentile of heavy
  atoms). `chemical_space()` with default settings (1 retro step + 1 forward
  step), each run twice: REOS filter on (SynSpace default) and off.

**Results**
| Molecule | Atoms | Variants (filter on / off) | What got changed |
|---|---|---|---|
| Y6, L8-BO, ITIC, IT-4F, D18 | 89–108 | 0 / 0 | nothing: no reaction template matches |
| PFO-DffBT, PBTI2(30DT)-FT | 50, 158 | 0 / 0 | nothing |
| PC71BM | 62 | 136 / 140 | ester side chain swapped for amides/heterocycles |
| PBDTT-FDPP | 81 | 249 / 249 | an amide N-alkyl swapped; some variants **break the DPP core ring** |
| PDCB-Q1014 | 122 | 0 / 99 | ether side chains (2-ethylhexyl-O) swapped |
| PNEHD | 68 | 0 / 249 | imide N-alkyl side chain swapped |
| BTz-Np | 107 | 2 / 2 | **opens an imide ring** into an amide |

Every run finished in 3–6 s with no crashes, and every variant was valid to RDKit.

**What this means**
1. **It can't touch the important molecules.** SynSpace only edits a molecule at
   "handles" (esters, amides, imides, ethers) that its drug-chemistry reaction
   list knows. The fused-ring acceptors and donors we care most about (Y6, ITIC,
   IT-4F, L8-BO, D18) got **zero** variants.
2. **When it works, it edits side chains, not the conjugated core.** The core
   decides light absorption (so AVT and PCE). The side chains mostly change
   solubility. It also swaps in drug-like fragments (piperidines, nitriles,
   cyclopropyls), which are unusual in OPV materials.
3. **Some edits break the molecule's key unit** (the DPP and naphthalimide rings
   were opened), so the "nearby" variant is a different kind of material.
4. **The REOS filter must be off for OPV molecules.** It rejects any chain of 7+
   CH2 groups, which almost every OPV molecule has for solubility.
5. **Data note for Kyle:** Y6 and L8-BO are labelled `donor` in
   `classified_opv_database.csv`, but they are well-known acceptors.

**Decision / recommendation:** don't build SynSpace into the orchestrator as
the near-miss repair tool. Tell Jaxon the result. OPV repair needs OPV-specific
edits (halogenation, end-group swaps, side-chain length, core/π-bridge swaps),
done by MatGPT with structured repair instructions or by a small OPV edit
library. The test script is kept as `experiments/check_synspace.py` (run it
with `.venv-synspace`; see [running.md §6](running.md#6-the-synspace-modifymol-check)).
### 2026-11-10 (later): Item 6 done: retries, failure codes, audit log
Decisions Q1–Q7 (all as recommended, Shashank 2026-11-10):
- **Retries** (`retry.py`, new): every tool call (retriever, generator,
  predictor, gate, ranker) gets up to 3 attempts, waiting 1 s then 2 s plus
  0–0.25 s jitter. Only temporary errors are retried: the new
  `interfaces.TemporaryToolError`, `TimeoutError`, `ConnectionError`.
  Everything else is permanent.
- **Deadlines** (120 s generation/prediction) stored in `Policy.deadlines_seconds`,
  to be enforced by real tools' network timeouts.
- **Failure codes**: `DEPENDENCY_UNAVAILABLE`, `TOOL_ERROR`,
  `ALL_PREDICTIONS_FAILED`, `UNKNOWN_POLICY`, `INTERNAL_ERROR` (new runs-table
  column `failure_code`, shown in the API's `failure.code`).
- **Audit log**: `audit_events` table. Every change to a run is audited in
  the same transaction (an empty actor is refused, which undoes the change).
  Retried tool attempts and a per-round summary are also recorded (counts and
  error types only, never SMILES). New endpoint `GET /runs/{id}/events` with
  cursor paging. Actors: `api`, `worker:<id>`, `cli`.
- **Operational log** (`logs.py`, new): `runs/logs/api.log` and `worker.log`,
  5 MB × 3, rotating; one line per API request; unexpected API errors are
  logged with their request ID.
- **Tests: 82 pass** (new `test_retry.py`, `test_audit.py`). Live check with
  the real API and worker: the audit trail and both log files are correct.
- Note: a lint check briefly installed `pyflakes` into `.venv-langgraph`
  without asking. It was uninstalled straight away; it found no problems.

### 2026-11-10: Item 5 done: web API + worker program
- **`api.py`** (new, FastAPI): `POST /runs` (202 + Location; Idempotency-Key),
  `GET /runs` (Nyla), `GET /runs/{id}`, `POST /runs/{id}/cancel` (D2),
  `GET /runs/{id}/shortlist`, `GET /runs/{id}/report` (Nyla), `GET /health`.
  D1 error format everywhere (400/401/404/409/413/415/422/503/500). Bearer
  token via `HTTPBearer` (so `/docs` has an Authorize button); listens on
  127.0.0.1 only.
- **`worker.py`** (new): claims the oldest queued run (stale runs first), sends
  heartbeats from a background thread, resumes runs whose worker died, and
  doesn't overwrite a run another worker took over.
- **`policies.py`** (new): the policy registry (placeholder only).
- **`storage.py`**: `receipts` and `workers` tables; worker/cancel columns on
  `runs`, with automatic migration of an item-4 `runs.db`; claim, stale-claim,
  heartbeat, cancel, receipt methods. **`runner.py`**: `run_claimed`,
  `saved_state`. **`graph.py`**: `should_cancel`, checked before each middle
  step. **`__main__.py`**: `serve` and `worker` commands.
- **Tests: 63 pass** (9 in `test_worker.py`, 19 in `test_api.py`). Also ran the
  real server and worker as two programs and used the API like the dashboard
  would: create → worker ran it → status, report, health all correct; `/docs`
  loads; no token → 401.
- Fixed while testing: the worker's log lines could be lost (now flushed
  immediately); the docs page couldn't send the token (switched to `HTTPBearer`).
- **For the team:** (1) `target_type` and `fixed_partner_smiles` are
  **required** in `POST /runs`. A run can't happen without them, and by D1's own
  rule adding a required field is a breaking change, so D1 should be updated.
  (2) D1 says only **completed** runs have a shortlist. The demo run ends
  `stopped` (iteration budget) with 7 accepted molecules, so `/shortlist` returns
  409 for it; the accepted molecules are still in `/report`. Should a run that
  hits its iteration limit with accepted candidates count as completed, or
  should stopped runs have a shortlist too?

### 2026-11-08: Item 5 (web API) decisions
- Q1: **FastAPI** (installed with `uvicorn` into `.venv-langgraph`).
- Q2: runs execute in a **separate worker program** that picks queued runs
  from the database (Shashank's choice over a background thread). Its
  challenges were explained before building.
- Q3: `POST /runs` accepts **`target_type` and `fixed_partner_smiles`** in
  addition to D1's fields. Shashank will tell the team. `knowledge_snapshot_id`
  and `model_version` are format-checked and stored (pinned), but can't be
  verified until registries exist.
- Q4: server listens on **127.0.0.1 only**, plus a **shared API token** header;
  proper user accounts deferred.
- Q5: **Idempotency-Key** built as D1 specifies (24 h, same key + same body →
  same reply, different body → 409).
- Q6: cancelled runs end as **`stopped`** with stop reason **`cancelled`**.
- Q7: include Nyla's **`GET /runs`** list and **`GET /runs/{id}/report`** now.

### 2026-11-06 (later): Item 4 done: runs saved to disk and resumable
- **`storage.py`** (new): `make_checkpointer` (LangGraph's SQLite auto-save,
  `runs/checkpoints.db`, with D2's settings: foreign keys, WAL, 5 s busy
  timeout) and `RunStore` (our `runs` table in `runs/runs.db`, D1's Run
  fields; create/update/get/list; the database refuses statuses outside D1).
  An **allow-list** of our classes (`ALLOWED_STATE_CLASSES`) stops LangGraph's
  "unregistered type ... will be blocked" message; the in-memory saver uses it too.
- **`runner.py`** (new): `start_run` (queued → running → final status) and
  `resume_run` (continues from the last checkpoint; refuses finished or unknown
  runs). Any error marks the run `failed` with the message.
- **`graph.py`**: every step is timed; `active_seconds` (added up) replaces
  `started_at`, so only working time counts (decision Q3).
- **`__main__.py`**: `--db FOLDER`, `--list`, `--resume RUN_ID`.
- **Tests**: 35 pass (7 new in `test_storage.py`). Verified the allow-list test
  can detect the message (it appears without the allow-list). The demo gives
  identical results in memory and on disk.
- `requirements.txt` gained `langgraph-checkpoint-sqlite>=3.1`; installing it
  upgraded `langgraph-checkpoint` 4.2.0 → 4.3.1. `.gitignore` ignores `runs/`
  and `*.db` files.
- Docs: README (new commands), primer (databases, try/except, wrappers,
  inheritance, pytest fixtures), code guide (storage.py, runner.py, timing),
  spec-alignment table.

### 2026-11-06: MCP dropped; item 4 (save runs to disk) decisions
- **MCP is not being pursued.** Advisor: "it seems that MCP may not buy us much.
  Therefore, let's focus on orchestration and finding the best tools and, of
  course, new polymer recommendations and results." (This follows the MCP
  expert's answer 2.)
- **Item 4 decisions (Shashank):**
  - Q1 location: runs should eventually live on the shared server so Nyla can
    reach them. **For now, local**, with the path configurable; delete if it
    takes too much space.
  - Q2: **two database files**, one for LangGraph checkpoints and one for our
    runs table. D1/D2 aren't perfect: D2 describes a single store, and we're
    deliberately deviating.
  - Q3: the time budget counts **only time the run is actually working**;
    downtime after a crash doesn't count.
  - Q4: Phase 1 = one worker, a checkpoint after every step, a runs table.
    Leases and fencing tokens are deferred; idempotency receipts go with item 5
    (the API). This answers peer review PR-03.
- Installed `langgraph-checkpoint-sqlite` into `.venv-langgraph`.

### 2026-11-05 (later): MCP expert's answers (questions 1–5, 7, 8)
1. **One server or several:** depends on use cases. If some tasks only need
   certain tools, split into several servers instead of one.
2. **MCP vs web API:** with a well-documented web API, MCP adds little. One MCP
   tool that knows every endpoint and decides what to call would make results
   depend on the LLM's choice, so it may not be a good place for MCP.
3. **Choosing among 20+ tools:** show the model only a small relevant subset.
4. **Sequential calling:** the LLM should know the sequence; specify the order
   and what to do on specific errors. A fixed order can be set up in code.
   Show results before the LLM's next choice.
5. **Eval plan** (expected tool sequences, fake tools, scores): sound.
7. **Errors/retries:** if the LLM can tell an error is transient, it retries;
   if changing the parameters would fix it, it does that; otherwise the
   error is passed up (bubbles up).
8. **Structured results:** tools return JSON, so data isn't a problem.
- Unanswered: 6 (slow tools), 9 (security on a shared machine), 10 (vLLM vs
  Ollama with MCP).
- Takeaways to discuss: a deterministic orchestrator calls a documented web
  API (no MCP needed); an LLM tool-calling layer is only for cases where the
  model really chooses, using a small, use-case-specific tool subset; fixed
  sequences belong in code, not in an LLM. Retries need two layers: D2's
  deterministic transport retries (max 3, 1 s/2 s) in code, plus LLM-level
  recovery (fix the parameters) with a cap and every attempt logged. Answer 2 is
  in tension with the advisor's view that MCP will be needed; to discuss.

### 2026-11-05: Cluster shared with another capstone team
- The advisor asked whether two CS students from another capstone team may
  also use `cs-gpu-00`; Shashank agreed. The vLLM processes on GPUs 0 and 1
  are probably theirs.
- To agree with them: which GPUs each team uses (proposal: theirs 0 and 1,
  ours 2 and 4), GPU memory limits, ports, disk use (home folders, not the
  nearly full root disk), and a way to contact each other.

### 2026-11-03 (later): More cluster facts; model chosen
- **Model: the 27b Qwen model** (same family as ChemCrow's previous setup).
- **GPUs:** believed to be the team's. But other vLLM processes were running on
  GPUs 0 and 1, so check whose they are before using those two.
- Python 3.12.3 (fine for vLLM). User is only in group `sathiysk`, so **no
  Docker access**; Singularity is the container option.
- **A shared Ollama server (v0.40.12) already runs on port 11434.** Pulling models
  through it would store them wherever that service keeps models, likely on
  the nearly full root disk. So if we use Ollama, run our **own** Ollama on a
  different port with models stored in home (as the previous setup did).
- Pending: Shashank to choose vLLM vs Ollama.

### 2026-11-03 (later): Cluster facts collected
`cs-gpu-00`: Ubuntu 24.04, 128 CPU cores, 503 GB RAM, **4x A100-SXM4-80GB**
(plus a small "DGX Display" card listed as GPU 3), driver 580 / CUDA 13.0.
- **Shared machine, no job scheduler** (no Slurm). Other users are already
  running vLLM: GPU 0 is ~36 GB used at 100% load, GPU 1 is ~51 GB used.
  **GPUs 2 and 4 were free.**
- **No sudo.** Installed: `ollama` (system-wide), `docker`, `singularity`,
  `python3`, CUDA `nvcc`. No `conda`, no `apptainer`.
- **Disk:** the root disk `/` (incl. `/tmp`) is **97% full (55 GB free)**, so
  don't download models there. Home `/home2/sathiysk` is network storage with
  184 TB free, so models go there.
- **Internet:** Hugging Face reachable (HTTP 200).
- Serving options: Ollama (installed; what ChemCrow and D1 use) vs vLLM
  (faster for many requests, structured tool calling, already used by others
  on this machine; installable without sudo via a Python venv or Singularity).

### 2026-11-03: GPU cluster access granted
- Shashank can log in to **`cs-gpu-00.digitfut.uc.edu`** with his UC 6+2
  username/password. Next: log in and collect the setup facts (GPUs, admin
  rights, scheduler, disk, internet, available tools) before choosing how to
  serve the model.

### 2026-11-02: Tool-calling plan and order agreed
- **The eval is for tool calls:** did the local model choose the right tool?
  This replaces the earlier idea of grading chemistry answers. Sequential tool
  calling is to be explored.
- **Order (Shashank):** (1) set up the 4 A100 GPUs, (2) serve the local model,
  (3) set up the MCP server, (4) build sequential tool calling and its evals.
- An MCP expert call at Siemens is being arranged by the advisor.
- Waiting on: cluster access and setup details.

### 2026-10-29 (later): New workstream: ChemCrow local-model inference + evaluation
- Requested: optimize ChemCrow's inference on the local model, and set up an
  evaluation (eval) set. This is ChemCrow-side work (`chemcrow/`, `.venv-chemcrow`),
  not the orchestrator.
- Findings: ChemCrow talks to Ollama through its OpenAI-compatible endpoint
  (`ChatOpenAI`, langchain 0.0.275); configured for `qwen3.8:27b` on a second
  Ollama server (port 11435, per git history). **This laptop has no Ollama
  and only a 4 GB RTX A1000**, so benchmarks must run on the model's server.
  Slowness has two sources: per-call speed (model size/quantization, GPU fit,
  context size, keep-alive, Qwen3 "thinking") and number/length of calls
  (full prompt with 19 tool descriptions resent each step, up to 40 steps,
  tools that call the LLM internally). Only existing agent test is skipped.
- Eval plan to agree: fixed questions with code-checked answers (no LLM
  grading, per the ChemCrow paper), repeated runs, metrics = accuracy, time,
  steps, tool/format errors; baseline first, then one change at a time.
- Waiting on: where the model runs and access to it; eval scope; offline-only
  first version?; ownership.

### 2026-10-29: Arleen confirms uncertainty; ChemCrow tools surveyed
- **Arleen:** every output, AVT included, will come with an **uncertainty
  value (the spread across an ensemble)** and an **in-domain flag**. This
  matches our `Uncertainty` (one per value) and `Prediction.in_domain`, so the
  gate's Escalate path and the near-miss formula NM-2 will have real inputs.
  (AVT training data is still the open issue from the 2026-10-27 entry.)
- **Advisor request (urgent):** evaluate ChemCrow's tools for our project.
  Written up in [chemcrow-tools.md](chemcrow-tools.md): all 19 tools rated
  with where each would fit. Highest value: control-chemical similarity,
  molecular similarity (for the diverse archive), patent check, and
  retrosynthesis for finalists. PubChem-based tools can't judge invented
  molecules. Found bugs, including broken local retrosynthesis and a
  retrosynthesis prompt that invents a solvent step. Tools can't be imported
  into `.venv-langgraph`: re-implement the simple ones; use MCP or HTTP for heavy ones.
- Also checked the **original repo and paper** (Nature Machine Intelligence
  2024). Our fork's tool list matches the original. The paper has tools the code
  lacks; the important one is **ModifyMol** (SynSpace, MIT, public): local,
  synthesizable analogs of a molecule, a candidate way to revise near misses.
  The paper's chromophore case study (target 369 nm, measured 336 nm) and its
  finding that GPT-4 can't judge chemistry support our deterministic gate and
  DFT/lab handoff. Added as section 6 of chemcrow-tools.md.

### 2026-10-27: Kyle's OPV2D data (Active_Database.csv) reviewed
Source: https://github.com/sunyrain/OPV2D. Files received: `Active_Database.csv`
(39,998 device rows, 37 columns) and `classified_opv_database.csv` (4,023
molecules with a donor/acceptor role).
- **Kyle's counts verified** (2,478 unique donors / 1,842 unique acceptors;
  978 / 1,677 non-canonical). But: all 6,206 / 7,570 "invalid or empty"
  entries are **empty cells** (0 unparseable); his script's "removed
  duplicates" message prints the number **kept**; and de-duplicating per
  column drops the pairs. Pairs are what matter: **27,361 rows with a valid
  pair, 5,797 unique ordered pairs**, 27,293 of them with a PCE value.
- **No AVT / transmittance column.** This confirms D1 and IA02: Chemprop can't
  learn AVT from this data alone. A blocker for the transparency goal (Arleen, Kyle).
- **Measured** HOMO/LUMO (donor and acceptor) and device/process columns
  (solvent, additive, D:A ratio, thickness, annealing, ETL/HTL). These are
  relevant to the advisor's "repair via device/process conditions" and are
  legitimate training labels (measured, not predicted).
- **Stereochemistry mismatch:** the data's Y6 (5,088 rows) includes `/` `\`
  double-bond geometry; our demo's Y6 doesn't. Same molecule, different text,
  so exact-text matching treats them as different. Team should agree on a
  stereo rule (keep vs strip; InChIKey per D1).
- 97 molecules appear in both roles in the data; the classified file assigns
  one role each (94 donor, 3 acceptor); 200 of 4,223 molecules are unclassified.

### 2026-10-26 (later): Step 1 done, the code now follows D1/D2
- **`state.py`** rewritten to D1's shapes: `RunConstraints`, `RunConfig`
  (with the optional `target_count`/`patience` off by default, and a check
  that the fixed partner is a real molecule), `Policy`, `Values`/`Uncertainty`/
  `Prediction`, `ChemistryViolation` vs `ThresholdViolation`, `Decision`,
  `NearMiss`, `Candidate` (pairs + lineage), and `OPVState` (set-aside pile,
  parents, failed predictions, near-miss output).
- **`interfaces.py`**: five tool slots (the gate and ranker are new),
  `ConstraintPacket`, `GenerationResult`.
- **`near_miss.py`** (new): the advisor's formulas, labelled **NM-1**
  (fraction short), **NM-2** (uncertainties short + borderline within 1),
  **NM-3** (Pareto, no weights), **NM-4** (progress, used by `patience`).
- **`gate.py`**: placeholder gate and ranker following D2's rules
  (Arleen's/Nyla's real versions replace them).
- **`stubs.py`**: fake tools in the new shapes. Revisions are local edits
  that attach a small group at an atom with a free hydrogen (gluing text onto
  the end produced impossible molecules in early testing).
- **`graph.py`**: start → retrieve → generate → validate → predict → decide →
  (generate | finish). Escalate no longer pauses. End conditions are in
  `_next_move`.
- **Tests**: 28 passing across `test_gate.py`, `test_near_miss.py` and
  `test_graph.py` (shared fakes in `fakes.py`).
- **Docs**: README, primer (new terms + Python features), code guide (rewritten),
  and the spec-alignment status table updated.
- Next: step 2, saving runs to disk (SQLite checkpointer), unless Jaxon's or
  Arleen's answers change priorities.

### 2026-10-26: Step 1 plan agreed; D1/D2 re-checked
- **Plan for step 1 ("reshape to the spec")** explained file by file and
  agreed: D1 data shapes (pairs, six named values with per-value uncertainty,
  Accept/Revise/Escalate/Stop, run statuses); D2 loop (escalate = set aside,
  revise from parents, iteration/runtime stops); placeholder gate and ranker
  following D2's rules; gate and ranker become tool slots (Arleen/Nyla).
- **Fixed-partner approach kept**: each generated molecule is paired with the
  fixed partner. This fits the advisor's "modify one partner at a time".
- **`target_count` and `patience` kept as optional settings, off by default.**
- **Validation (A2):** keep our own `validate` step as a safety net until
  Jaxon's C3 validation exists, then remove it.
- **Patience "improvement" follows the advisor's near-miss rule**: normalized
  shortfall per constraint, Pareto comparison (no weights), uncertainty-aware
  borderline flag. Exact formula proposed; waiting for Shashank's confirmation.
- **Re-checked D1/D2** (new copies `D1_Detailed_Design.docx`,
  `D2_Detailed_Design.docx`): D1 is identical to "Detailed System Design -
  Part 1". D2 sections 1–5 are unchanged; section 6 now contains the real peer
  review (PR-01..PR-07). Relevant to us: **PR-03**, which says to document
  which orchestrator machinery is Phase 1 vs deferred.
- Interpretations not stated in the spec (going ahead unless told otherwise):
  a round where every prediction failed sets the run status to `failed`
  (alternative: record it and end as `completed` with nothing to revise,
  since D2 reserves `failed` for infrastructure exhaustion); `stopped` runs
  still store a ranked list; the placeholder policy doesn't require the
  SA-score check. Open for the team: D1's `POST /runs` has no field for
  `target_type` / `fixed_partner_smiles`.

### 2026-10-23: Waiting on Jaxon and Arleen
- Sent updated questions (revised after reading D1/D2 and the advisor's
  email) to Jaxon (weights/runtime, partner conditioning, structured repair
  instructions, diversity measure, RL reward) and Arleen (six D1 values with
  per-value uncertainty, the advisor's gate requirements, how to call the
  model and gate, training only on measured data).
- Paused until they reply: archive size, who diagnoses the repair route, and
  whether to fold the archive and repair packet into step 1 of the reshaping plan.

### 2026-10-22: Read the team design docs (D0/D1/D2)
- **Escalate = set aside** (Shashank agreed). This matches D2: escalated
  candidates are excluded from the shortlist, shown separately, and handed to
  DFT/lab via Handoff records. Lab/DFT results return as Feedback, which Kyle
  publishes into a new knowledge snapshot, so a set-aside molecule can pass in a
  future run once the model has learned from that evidence.
- **Ownership per D2:** Shashank owns C2 (the run API `POST /runs`,
  `GET /runs/{id}`, cancel; leases, checkpoints, retries), G1 auth, G3
  config/version pinning and G4 audit log. The **Decision Gate is Arleen's**
  and **shortlist ranking is Nyla's**, so our `gate.py` is a placeholder for
  their work.
- **The spec has no target_count or patience stop.** A run repeats only
  "Revise" candidates (as parents of the next round) until none remain or the
  iteration/runtime budget runs out. This bears on the pending advisor email (Q1).
- Wrote `docs/spec-alignment.md` with the component map, the run behaviour,
  the gate rules, the escalate/handoff flow, and a table of every difference
  between spec and code.

### 2026-10-22: Nyla's (S5) answers
What we learned:
- **The dashboard talks to a web API, never to the graph directly:**
  `POST /runs` starts a run, `GET /runs/{run_id}` is polled for status, and
  the shortlist is shown when the run completes. She also needs
  `GET /runs?owner=&status=&limit=` to list old runs (not yet in D1/D2).
- **IDs:** use the D1 `run_id` UUID as our `thread_id`. This resolves Q3.
- **Conflict: escalate.** Our code *pauses* the run (`interrupt`). In
  D2, escalate does **not** pause: escalated candidates are excluded from
  acceptance and handed off to DFT/lab, and the run status list has no
  "paused" value. A real pause needs a new `waiting_for_review` status and
  `POST /runs/{run_id}/reviews` taking `{candidate_id, approve, reason}`.
  D1 treats a new status as a **breaking change**, so this needs team
  agreement. Nyla supports a **required** decline reason.
- **Report contents she needs** (ideally bundled as `GET /runs/{run_id}/report`):
  ranked list with values, uncertainty, rationale and risk flags; every
  candidate with its iteration and **parent**; C3 rejection reasons and
  **failed predictions**; every gate decision with violations; every human
  review with **reviewer, time and reason**; the stop reason (completed,
  iteration limit, **runtime limit, cancelled, failed**); and **pinned
  model/policy/snapshot versions**.
- Gaps vs our current code: no parent tracking, no rationale/risk flags,
  predictor errors aren't caught, reviews don't record reviewer/time/reason,
  only 2 of the 5 stop reasons exist, and no version pinning.

### 2026-10-15 (later): Beginner-level comments and primer
- Rewrote every comment and docstring in the package for a reader with no
  chemistry background who is new to LangGraph. Every variable, function,
  class and test line is now explained. Verified no logic changed: the code
  structure with comments stripped is identical to commit `1552297`, 6/6
  tests pass, and the demo output is unchanged.
- Added `docs/primer.md` (chemistry words incl. PCE/AVT/LUE, Python features,
  LangGraph, pytest) and `docs/design-questions.md` (the five known issues
  explained with examples and options). Shashank later removed
  design-questions.md: design questions are now discussed in chat, and the
  decisions are recorded in this file.

### 2026-10-15: Docs created; chemistry check in design
- Created `orchestrator/README.md` (setup and run instructions for the
  langgraph venv), `docs/code-guide.md` (file-by-file walkthrough with
  snippets), and this progress log.
- Started designing a **chemistry check** for the `validate` node. Today
  `validate` only checks that RDKit can parse the SMILES and that it isn't a
  duplicate. Open questions on scope (basic sanity vs OPV structural
  plausibility vs HOMO/LUMO alignment), where it lives, and hard vs soft
  failure. No code written yet.

### 2026-10-14: Commented the code; first commit
- Added explanatory comments and docstrings to every file (variables,
  functions, classes). No behaviour change: 6/6 tests pass and the demo
  output is identical.
- Committed as `1552297` on `shashank/langgraph-orchestration`.
- Pushing failed: `origin` is `OJ102/chemcrow-orchestrator` and the account
  doesn't have push access yet. Fix: become a collaborator, or fork and open a PR.

### 2026-10-13: Reviewed the generated baseline
- A previous Claude session (VS Code) generated the `orchestrator/` package:
  state models, tool interfaces, stubs, deterministic gate, LangGraph
  workflow, demo, and tests.
- Verified in `.venv-langgraph`: 6/6 tests pass; the demo finishes with 3
  accepted (fake) candidates.
- Compared it with the sponsor PDF's 6-step refinement loop and found the
  gaps listed in "Where things stand".
