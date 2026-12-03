# Session Handoff: Orchestrator Project Context

**Written 2026-11-10** at the end of a long working session, so a new session
(human or Claude) can continue without the old chat. Read this first, then
[progress.md](progress.md) for the full dated log.

> **To start a new Claude session:** say *"Read `orchestrator/docs/HANDOFF.md`
> and continue from 'Next steps'."*

---

## 1. Who and what

- **Shashank Sathiyanarayanan** is **CS Student 2, the LangGraph Orchestration
  Lead**, on the OMID USA–sponsored capstone *AI-Assisted Discovery and Synthesis
  of Transparent Organic Photovoltaic (OPV) Cells* (University of Cincinnati,
  graduating 2027). Advisor/sponsor: **Dr. Mohsen Rezayat**.
- **Goal:** find donor–acceptor molecule pairs for see-through solar cells that
  maximise AVT (transparency) and LUE (= AVT × PCE) while protecting PCE
  (efficiency), and hand the finalists to DFT/lab review.
- **Shashank's components (per team design doc D2):** C2 the orchestrator
  (including the run web API), G1 authentication, G3 configuration/version
  pinning, G4 logging and audit.

### The team
| # | Name | Role | Connects via |
|---|---|---|---|
| S1 | Kyle Russell | Data & knowledge pipeline (OPV2D, spectra, RAG corpus) | `Retriever` slot |
| S2 | **Shashank** | LangGraph orchestration | owns `orchestrator/` |
| S3 | Jaxon Polo | Candidate generation & validation (MatGPT, RDKit) | `CandidateGenerator` slot |
| S4 | Arleen Monteiro | Chemprop prediction **and the Decision Gate** | `PropertyPredictor` + `DecisionGate` slots |
| S5 | Nyla Spencer | Dashboard, reports, **shortlist ranking**, feedback | `Ranker` slot; calls the web API |

Other people: **Om Jadhav** (sponsor contact; CycleChemist/MatGPT; owns the
GitHub repo `OJ102/chemcrow-orchestrator`), **Dr. Hendsbee** (Brilliant
Matters; expert for borderline candidates).

---

## 2. How Claude should work with Shashank (important)

- **Shashank is a beginner**: no chemistry background, new to LangGraph. Explain
  every term and Python construct in plain language.
- **Teach while building:** before writing code, explain the plan **file by
  file**, ask design questions with a recommendation for each, wait for
  answers, then build. Check in after the first file of a step.
- **Comment everything:** every variable, function and class says what it is
  and why it's needed, written for a beginner. Formulas get IDs (e.g. NM-1)
  that can be cited.
- **Keep the docs updated** with every change: `orchestrator/README.md`,
  `docs/primer.md`, `docs/code-guide.md`, `docs/spec-alignment.md`,
  `docs/progress.md` (dated log). **Don't create a separate design-questions
  doc**: questions go in chat, decisions go in progress.md.
- **Ask before installing packages.** Commit only when asked, on the branch
  `shashank/langgraph-orchestration`, with the attribution line.
- **Never type passwords.** Shashank does any password entry (e.g. cluster login).
- Use they/them for teammates.

---

## 3. The repository

`C:\Users\abyss\Documents\Capstone\chemcrow-orchestrator` (a fork of ChemCrow).

- **Two virtual environments, never mix them:**
  - `.venv-chemcrow`: the old ChemCrow code (LangChain 0.0.275)
  - `.venv-langgraph`: the orchestrator (Python 3.10, LangGraph 1.2,
    langgraph-checkpoint-sqlite, FastAPI, uvicorn, RDKit, pytest, httpx).
    Run things with `.\.venv-langgraph\Scripts\python.exe ...`. VS Code tends to
    auto-activate the chemcrow venv: check with `python -c "import sys; print(sys.prefix)"`.
- **Git:** branch `shashank/langgraph-orchestration`. Commits on top of `main`:
  `1552297` baseline → `1d5a981` spec reshape + saving to disk → `b9b3532` web
  API + worker → `b315559` retries + audit log → `6276a65` handoff + SynSpace
  results → run guide. Shashank now **has push access** to
  `OJ102/chemcrow-orchestrator` (2026-11-10).
- **Step-by-step run guide** (tests, demo, API, SynSpace, reading the output):
  [running.md](running.md). The SynSpace experiment lives in
  `experiments/check_synspace.py` (venv `.venv-synspace`).

### `orchestrator/` package
```
state.py       D1 data shapes: RunConfig, Policy, Prediction, Decision, Candidate, OPVState
interfaces.py  the 5 tool slots + ConstraintPacket + TemporaryToolError
near_miss.py   advisor's near-miss formulas NM-1..NM-4
gate.py        PLACEHOLDER gate (Arleen's) and ranker (Nyla's), D2 rules
stubs.py       FAKE retriever/generator/predictor (all numbers are fake)
graph.py       the LangGraph loop: start→retrieve→generate→validate→predict→decide→(generate|finish)
storage.py     SQLite: checkpoints.db + runs.db (runs, receipts, workers, audit_events)
runner.py      start_run / run_claimed / resume_run / saved_state; failure codes
policies.py    policy registry (only "placeholder-0")
worker.py      the worker program: claims queued runs, heartbeats, recovers crashed runs
api.py         FastAPI web API (D1/D2 endpoints + Nyla's list/report + events + health)
retry.py       D2 retry rules for every tool call
logs.py        rotating operational logs (runs/logs/)
__main__.py    demo + `serve` and `worker` commands
tests/         82 tests (fakes.py + test_gate/near_miss/graph/storage/worker/api/retry/audit)
docs/          running (how to run + read output), primer, code-guide, spec-alignment, chemcrow-tools, progress, HANDOFF (this file)
```

### How to run
```powershell
.\.venv-langgraph\Scripts\python.exe -m pytest orchestrator/tests -v     # expect 82 passed
.\.venv-langgraph\Scripts\python.exe -m orchestrator                     # demo (fake tools)
$env:ORCHESTRATOR_API_TOKEN = "secret"; .\.venv-langgraph\Scripts\python.exe -m orchestrator serve --db runs --port 8100
.\.venv-langgraph\Scripts\python.exe -m orchestrator worker --db runs    # second terminal
# then open http://127.0.0.1:8100/docs, click Authorize, paste the token
```

---

## 4. Source documents (outside the repo, in `C:\Users\abyss\Downloads`)

- **D0** `Design Document.docx`, **D1** `D1_Detailed_Design.docx` (= "Detailed
  System Design - Part 1": data model + `/api/v1` contract), **D2**
  `D2_Detailed_Design.docx` (orchestrator, gate, outputs, G1–G4, peer review
  PR-01..07), `Assignment_4_Consolidated_DRAFT.pdf` (all of them).
- Sponsor PDF `OMID_Sponsored_CAPSTONE_Transparent_OPV_2027 (1).pdf` (has the
  student role table and "Phase 1 = Chemprop only").
- Kyle's data: `Active_Database.csv` (OPV2D, 39,998 device rows) and
  `classified_opv_database.csv`. Repo: github.com/sunyrain/OPV2D.
- **Gotcha:** the sandboxed shell can't see Downloads; the Read tool can. To
  extract .docx/.pdf text, run Python/pdftotext with the sandbox disabled
  (read-only) and write the output to the scratchpad.

---

## 5. Decisions already made (summary; details and dates in progress.md)

**Architecture**
- The orchestrator follows D1/D2. Deviations are documented in spec-alignment.md.
- **Fixed-partner approach:** each run designs one side (donor or acceptor)
  against a fixed partner molecule.
- **Escalate = set aside** for DFT/lab review; the run never pauses.
- **Gate and ranker are tool slots** (Arleen's and Nyla's); ours are placeholders.
- **Our RDKit `validate` step stays as a safety net** until Jaxon's validation exists.
- `target_count` and `patience` are optional extras, **off by default**.
- **MCP dropped** (advisor, 2026-11-06): "MCP may not buy us much"; focus on
  orchestration, the best tools, and new polymer recommendations.

**Advisor's near-miss guidance (2026-10-23)**
- Keep near misses. Rank them by uncertainty-aware normalized violations plus
  Pareto (no weighted scores). Escalate borderline ones (within 1 uncertainty).
  Never retrain on predictions. Send structured repair instructions, with
  machine-readable gate output.
- Implemented as formulas NM-1..NM-4 in `near_miss.py`; the borderline cut-off
  is `BORDERLINE_SIGMAS = 1.0`.

**Items 4–6 (all done)**
- Two SQLite files (checkpoints + runs); the time budget counts **working
  time only**; leases/fencing deferred (PR-03).
- A **separate worker program** with heartbeats (20 s) and stale takeover (60 s);
  FastAPI on 127.0.0.1 with a shared bearer token; Idempotency-Key per D1.
- Cancel → `stopped` with reason `cancelled`.
- `POST /runs` **requires** `target_type` and `fixed_partner_smiles` (a breaking
  change versus D1; agreed as team decision 6, 2026-12-02).
- **Retries:** 3 attempts (1 s, 2 s + jitter) for temporary errors only.
- **Failure codes:** DEPENDENCY_UNAVAILABLE, TOOL_ERROR, ALL_PREDICTIONS_FAILED,
  UNKNOWN_POLICY, INTERNAL_ERROR.
- **Audit log:** written in the same transaction as each change; no SMILES.
- **Rotating log files.**
- **Deadlines enforced (2026-12-03):** 120 s per generator/predictor attempt; late = temporary error (retried).

---

## 6. Open questions / waiting on others

- **Jaxon:** how MatGPT uses parents and structured repair instructions;
  partner conditioning; where it runs (Python 3.9); diversity/similarity measure.
- **Arleen:** confirmed every output, AVT included, has an ensemble uncertainty
  and an in-domain flag. Still open: real AVT training data (OPV2D has **no AVT
  column**), and how to call her model and gate.
- **Team:** decisions 6–8 settled 2026-12-02 (see §7 item 3a). Still open: (9) the
  gate thresholds (peer review PR-06): Arleen to propose them from measured model
  error; blocked on Om's PCE folds 2–5.
- **Kyle:** v3 of the molecule CSV arrived 2026-12-02; it's on the cluster in `~/llm/data/`
  and `cluster/opv_tools.py` reads it (see §7 item 1). Tool startup fixed (228 s → 5.5 s).
- **Kyle's data review:** de-duplicate **pairs**, not molecules (27,361 valid
  pair rows, 5,797 unique pairs); his "invalid" counts were all empty cells.

---

## 7. Next steps (in Shashank's order)

1. ~~SynSpace / ModifyMol testing~~ **Done 2026-11-10** (in a throwaway
   `.venv-synspace`). Result: zero variants for Y6, ITIC, IT-4F, L8-BO and D18;
   it only edits side chains at ester, amide, imide or ether handles, sometimes
   breaks the core ring, and its REOS filter rejects normal OPV alkyl chains.
   **Not suitable** as the near-miss repair tool. Details are in progress.md.
   Told Jaxon and Kyle (2026-11-27). **Kyle's fix arrived 2026-11-28:**
   `molecule_summary_with_ids.csv` (pair counts per role + `primary_role`). It's on the
   cluster in `~/llm/data/` and used by `cluster/opv_tools.py`. His remaining clean-up:
   129 repeated names, 128 nameless rows, 13 ties without a note.
   **v3 arrived 2026-12-02** (same file name): two SMILES columns, with and without stereo
   marks. `opv_tools.py` reads it and merges same-name rows that differ only in stereo marks
   (37 groups / 75 rows in v3; Kyle didn't merge them himself). Still open for Kyle: those
   37 groups, 128 nameless rows, 13 ties without a note, 44 mixed-role molecules.
2. **Local LLM on the GPU cluster** (in progress). **Done 2026-11-14:** vLLM
   serving `Qwen/Qwen3.8-27B` on GPU 2 (tmux session `vllm`, port 8200,
   SSH key login `ssh uc-gpu`); smoke test passed. **Multi-step tool calling
   works** (`cluster/agent.py` + 4 real tools over Kyle's molecules in
   `cluster/opv_tools.py`; results feed into the next call; demo-ready), and
   **with 12 of ChemCrow's own tools** (`cluster/chemcrow_tools.py`, toolsets +
   router, `--compare`; 2 PubChem-rename bugs fixed in `chemcrow/`). **Tool-choice
   eval done 2026-11-20** over all 25 tools (`run_eval.py`, 63 cases x 4 setups):
   97–98% first-tool accuracy, 92–94% task success; thinking off and router
   recommended. **4 fixes applied** (no placeholder tools, anti-loop,
   empty-answer retry, OPV names → opv group): re-run **100% in all 4 setups**
   (same 63 questions). How-to and results: [cluster/README.md](../../cluster/README.md).
   Repeated 2026-11-23: 100% again. **External eval set** (`cluster/eval_ext/`,
   26 stricter cases + 7 offline tests): offline 7/7, live 97/104; the only real
   mistake is guessing a molecule when the user doesn't answer a clarification.
   **Done 2026-11-24:** rule 6 (ask with the Human tool; never guess) + neutral mock
   Human reply. missing-molecule 4/4, hum-* 12/12; full re-run ours 250/252, external
   94/104. The remaining misses are strict route checks with correct answers, plus Y6's
   data label (see cluster/eval_ext/results/2026-11-24-summary.md). Not committed yet.
   2026-11-25: third set, `cluster/eval_boundary/` (23 cases): 86/92. Every failure is the
   model trying an extra related tool after a broad or unavailable result.
   2026-11-26: rule 7 ("stop when you have enough") + mock reply "Answer with what you
   have" → boundary 91/92, ours 252/252, external 99/104 (Y6 label ×4 + 1 strict).
   Not committed yet. Possible next: a fresh held-out question set; average 2–3 runs per set.
   Original plan, for the
   ChemCrow tool-calling eval. Shashank's order (2026-11-02, MCP step dropped
   2026-11-06): (a) set up our GPUs, (b) serve the local model, (c) sequential
   tool calling + an eval of tool choice.
   - Cluster `cs-gpu-00.digitfut.uc.edu`: 4× A100 80 GB, no sudo, shared
     with another capstone team (GPUs 0/1 theirs, 2/4 ours). The root disk is
     97% full, so use `/home2/sathiysk`. A shared Ollama already runs on port
     11434; if we use Ollama, run our own on another port with models in home.
   - Model: the 27b Qwen. **Om's guidance (2026-11-14): the model is small, so
     optimize hard for it.** Don't rely on its reasoning: constrained/structured
     output for tool calls, very few tools per step, fixed sequences in code,
     short prompts with examples, low temperature, capped retries, and an
     eval to measure what actually helps.
   **2026-11-27: tool calling is good enough (~1% real errors); leave it.** Not doing
   distillation.
2b. **Om's checkpoint package** (`Downloads\wetransfer_checkpoint_package_2026-11-05_2203.zip`,
   packaged 2026-08-10 from `/home3/jadhavor/OPV`): the team's **trained model files only, no
   code**. Read `MANIFEST.txt` in it. What each file fills:
   - `matgpt/pretrain_prior` + `rl_finetuned_agent/donor_Y6_toxicity_full_run2_step500.pt`
     → the **generator slot** (MatGPT; the RL one makes donors for Y6 with a toxicity gate).
     The manifest says this RL run is **unverified as the production model**.
   - `moe2_p3/moe2/homolumo_exp_model.pth`: the shared GATv2 encoder, needed by everything below
     (and gives HOMO/LUMO) → `donor_homo_eV`, `acceptor_lumo_eV`.
   - `moe2_p3/p3/PCE_model_fold1.pth` → `pce_percent`. **Only 1 of 5 folds**, so it gives no
     uncertainty, and our gate treats None as untrustworthy.
   - `moe2_p3/spectral_opv_v2/` (2 folds + calibration a=0.950, b=0.300) → AVT (from Φ_vis).
     It must be passed explicitly (`--spectral_model_dir`), or the code silently uses another ensemble.
   - `opvc/ovp_random_forest_model.pkl` → donor/acceptor classifier (`opv_likeness`; could
     also settle the Y6 label question).
   - `toxicity/toxicity_random_forest_models.pkl` → Tox21 toxicity screen (12 assays).
   - `moe2` and `toxicity` came from side worktrees, not git (manifest warning).
   Plan:
   - (a) get the CycleChemist code + ONBOARDING.md, since the checkpoints can't be loaded without it;
   - (b) ask Om which RL run is the production one, and for PCE folds 2–5;
   - (c) make an inference venv on the cluster and smoke-test each model on Y6/PM6/D18;
   - (d) write adapters that satisfy `CandidateGenerator` / `PropertyPredictor` (Φ_vis→AVT,
     calibration, fold spread → uncertainty, LUE = AVT×PCE);
   - (e) add a stub/real config switch;
   - (f) run a real end-to-end run (donor for Y6);
   - (g) optionally, expose the predictors as agent tools and add eval cases.
   **Checked 2026-11-27 (read-only):** `/home3/jadhavor` no longer exists on our cluster
   (`/home/jadhavor` is a link to it, now broken). Om's current home, `/home2/jadhavor`,
   is private (`drwxr-x---`), so we can't read it. Om needs to share the CycleChemist code:
   a git repo link (best), a copy in a shared place, or read access.
   Agree with Jaxon/Arleen first who writes the adapters. Don't unpickle the files outside
   the cluster venv.
3. **Re-implement useful ChemCrow screens** (optional, later; overlaps with
   Jaxon's C3 validation and Nyla's C5 finalists) with structured results:
   controlled-chemical similarity (a hard stop), molecular similarity (for the
   bounded, diverse near-miss archive), patent check, and AiZynthFinder
   retrosynthesis for finalists. See [chemcrow-tools.md](chemcrow-tools.md).
3a. **Team decisions 6–9 written up 2026-11-30** for Shashank to take to the team
   (https://claude.ai/artifact/8Fxdt4JiDxvbgM9j5Kab71). Recommendations:
   - (6) add `target_type` + `fixed_partner_smiles` to D1 `POST /runs` as required fields;
   - (7) the run's own limits (round limit, patience) end as "completed", and cancel or
     time budget as "stopped". Today the round limit gives "stopped", so most runs have no
     shortlist endpoint;
   - (8) match molecules on mark-free SMILES (`isomericSmiles=False`) but report the full
     SMILES, using the same key in Kyle's de-duplication;
   - (9) Arleen proposes the gate limits from measured model error, the team approves them
     as policy `v1`, and we need PCE folds 2–5 from Om.
   Message to Om (code, production RL run, PCE folds, Φ_vis→AVT, versions) drafted.
   **2026-12-02: sent to the team; Kyle agreed with 8, nobody objected, so 6–9 are adopted.
   Done in code** (99 tests pass):
   - (6) already required in `api.py`/`state.py`; comments now say "decided", plus a 422 test;
   - (7) `graph.py` `_next_move`: round limit and patience → `completed` (stop_reason
     unchanged); only cancel and time budget → `stopped`. The demo now ends `completed`;
   - (8) `state.match_smiles` (canonical, `isomericSmiles=False`); `Candidate.pair_key`
     uses it, so duplicate checks in `validate` and the gate ignore stereo marks. Stored
     SMILES keep their marks. Kyle's v3 CSV will carry both forms;
   - (9) no code: a note in `policies.py`; `placeholder-0` stays until Arleen's numbers.
3b. **Done 2026-11-27:**
   - stand-in/real switch: `orchestrator/components.py`, `--components FILE`, `components.example.json`;
   - teammate guide `docs/plugging-in.md`;
   - messages to Kyle (Y6/L8-BO labels) and Jaxon (SynSpace) drafted for Shashank to send.
3c. **Done 2026-12-02: human reviews.** D2's C5 handoff/feedback endpoints, plus our
   `POST /runs/{id}/reviews` for declines (reason code + note). Reviewer comes from an
   `X-Reviewer` header. Details: progress.md 2026-12-02 (later); 113 tests. **Tell Nyla**
   (she owns C5 and the dashboard). Not built: feedback validation/publishing (Kyle's C1).
3d. **Done 2026-12-03: our last small spec items.** `POST /handoffs/{id}/close` and
   `/cancel` (our paths for D2's last lifecycle steps), and the 120 s deadlines are now
   enforced. 124 tests. Uncommitted. What's left of OUR spec: G1 roles (team call; the
   shared token is Phase 1). Fencing for several workers: **decided 2026-12-03 not to
   build it** (we run one worker; revisit only if we ever want several at once). Everything else
   waits on teammates. Next: Om's checkpoint. Om says the weights and vocabulary are in the
   package and the code is the private repo github.com/Vino-OPV/CycleChem (readable with
   Shashank's GitHub account; last commit 61a7696, 2026-08-11).
4. Later (waiting on teammates): connect the real tools (Jaxon, Arleen, Kyle) to the slots, the
   bounded diverse near-miss archive, full structured repair instructions,
   an LLM step for objective → constraints, prediction batch records.
