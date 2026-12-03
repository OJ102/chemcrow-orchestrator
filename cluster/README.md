# Local model on the GPU cluster (vLLM + Qwen3.8-27B)

Scripts for serving our local language model on `cs-gpu-00.digitfut.uc.edu`, for
the ChemCrow tool-calling evaluation. Set up and first tested 2026-11-14.

| File | What it does |
|---|---|
| [setup_vllm.sh](setup_vllm.sh) | One-time setup: Python venv, vLLM, and the model download (all in `~/llm`) |
| [serve_vllm.sh](serve_vllm.sh) | Starts the model server on **GPU 2** (every setting is explained in comments) |
| [smoke_test.py](smoke_test.py) | Quick "is it alive and can it call tools?" check |
| [opv_tools.py](opv_tools.py) | 4 **real** tools over Kyle's 4,023 OPV molecules (look up, most similar, properties, compare) |
| [agent.py](agent.py) | **Multi-step tool calling**: each tool result is fed back so the model can pick the next call |
| [chemcrow_tools.py](chemcrow_tools.py) | **All 25 tools**: ChemCrow's 19 (12 real + 7 mock) + ModifyMol + Human + the 4 OPV tools, in toolsets |
| [run_eval.py](run_eval.py), [eval/cases.json](eval/cases.json) | **Tool-choice evaluation**: 63 graded questions x 4 setups; results in [eval/results/](eval/results/) |

The copies that actually run live on the cluster in `~/llm/` (= `/home2/sathiysk/llm`).
After editing a script here, copy it over again (see "Updating a script" below).

## What's on the cluster

```
~/llm/
├── venv/          the SERVER's Python 3.12 environment: vLLM 0.33.0, transformers 5.20, torch 2.14 (15 GB).
│                  Install nothing else here: other packages can upgrade numpy past what vLLM accepts.
├── agent-venv/    the AGENT's environment for the OPV tools: openai, rdkit, pandas
├── chemcrow-venv/ Python 3.10 + ChemCrow with the laptop's .venv-chemcrow versions (LangChain 0.0.275)
├── chemcrow-src/  a copy of the repo's chemcrow/ package (installed editable into chemcrow-venv)
├── data/          molecule_summary_with_ids.csv (Kyle's molecule list with donor/acceptor counts;
│                  v3 of 2026-12-02 adds structures with and without stereo marks; used by
│                  opv_tools.py) and the older classified_opv_database.csv (fallback)
├── opv_tools.py, agent.py
├── hf/            the downloaded model Qwen/Qwen3.8-27B, BF16 (70 GB)
├── .api_key       the server's password (random; only readable by sathiysk)
├── logs/          setup.log, vllm.log
├── tmp/, uv-cache/  temporary files (kept off the 95%-full root disk)
└── setup_vllm.sh, serve_vllm.sh, smoke_test.py
```

## Logging in

The laptop has an SSH key, so `ssh uc-gpu` logs in without a password. The
`uc-gpu` alias is in `C:\Users\abyss\.ssh\config`. To revoke the key, delete
its line (`sathiysk-laptop-cs-gpu-00`) from `~/.ssh/authorized_keys` on the cluster.

## Everyday commands (from the laptop's PowerShell)

The server runs inside **tmux**, a program that keeps a terminal session alive on
the cluster after you disconnect.

```powershell
# Is it running? (lists tmux sessions; "vllm" = the server)
ssh uc-gpu 'tmux ls'

# Start the server (takes ~15 minutes the first time, while it compiles;
# ready when the log says "Application startup complete")
ssh uc-gpu 'tmux new-session -d -s vllm "bash ~/llm/serve_vllm.sh 2>&1 | tee ~/llm/logs/vllm.log"'

# Stop the server (frees GPU 2)
ssh uc-gpu 'tmux kill-session -t vllm'

# Watch the server's screen live (leave again with Ctrl+B, then D)
ssh -t uc-gpu 'tmux attach -t vllm'

# Run the smoke test
ssh uc-gpu '~/llm/venv/bin/python ~/llm/smoke_test.py'

# Who is using which GPU?
ssh uc-gpu nvidia-smi
```

**Using the model from the laptop.** The server only accepts connections from
the cluster itself. To reach it from the laptop, open an **SSH tunnel**: a
private pipe that makes the laptop's port 8200 lead to the cluster's port 8200.
Keep this running in its own terminal:

```powershell
ssh -N -L 8200:127.0.0.1:8200 uc-gpu
```

Then any program on the laptop can use `http://127.0.0.1:8200/v1` with model
name `qwen3.8-27b`. The API key is the content of `~/llm/.api_key` on the
cluster (`ssh uc-gpu cat ~/llm/.api_key`). Don't commit it to git.

**Updating a script** after editing it here (strips Windows line endings):

```bash
tr -d '\r' < cluster/serve_vllm.sh | ssh uc-gpu 'cat > ~/llm/serve_vllm.sh'
```

## First results (2026-11-14)

Server: GPU 2 only, BF16, 32,768-token limit, text only. Memory after loading:
**15.4 GB left for the working cache = room for ~220,000 tokens**, i.e. about
6–7 full-length conversations at the same time.

Smoke test (question: *"What is the molecular weight of benzene, SMILES c1ccccc1?"*;
tools offered: `molecular_weight` and `patent_check`):

| Test | Time | Result |
|---|---|---|
| 1. plain question, thinking off | 1.8 s | correct one-sentence answer |
| 2. tool choice, thinking off, `auto` | 1.2 s | ✅ `molecular_weight({"smiles": "c1ccccc1"})` |
| 3. tool choice, thinking off, `required` (format forced) | 3.1 s | ✅ same |
| 4. tool choice, thinking on, `auto` | 2.5 s | ✅ same (130 characters of thinking first) |

**How to read it:**
- **Speed:** about **20–27 tokens per second** for one request. A token is about
  ¾ of a word. That's normal for a 27b model on one A100, and the GPU can serve
  several requests at once, so an eval with many cases runs in parallel.
- **`auto`** = the model decides by itself whether to call a tool. **`required`** =
  vLLM forces it to produce a valid call to one of the listed tools. The first
  `required` call is slower (3.1 s) because vLLM builds the format rules once;
  later ones reuse them.
- **Thinking on** = the model writes hidden reasoning before answering. Slower,
  sometimes more accurate. Whether it helps our small model is a question for the
  real eval.
- One easy question proves the plumbing works, **not** that the model is good at
  tool choice. That's what the eval (next step) measures.

## Multi-step tool calling (agent.py)

**What it does:** the model gets a question and 4 real tools. Whenever it asks for
a tool, *our code* runs it and sends the result back, and the model uses that
result to choose its next call. This repeats until it answers. Our code stays in
charge: at most **8 model turns** and **3 tool errors** per question, then the
model must answer with what it has. Errors (e.g. an unknown name) go back to the
model with suggestions, so it can fix its call.

**Optimized for a small model** (Om's guidance):
- Tools pass short **names** (`"Y6"`), never 100+-character SMILES the model could mistype.
- Names match forgivingly (`y-6` = `Y6`), and unknown names come back with the
  5 closest names.
- 4 tools only, with short descriptions; 5 short numbered rules in the system prompt.
- A fixed random seed, so the same question gives the same run (repeatable demos).

**Run it** (the server must be running):

```powershell
ssh uc-gpu 'cd ~/llm && ~/llm/agent-venv/bin/python agent.py'                    # 4 demo questions
ssh uc-gpu 'cd ~/llm && ~/llm/agent-venv/bin/python agent.py --think'            # model reasons first
ssh uc-gpu 'cd ~/llm && ~/llm/agent-venv/bin/python agent.py -q "Is ITIC more similar to Y6 or to IT-4F?"'
```

> **Before presenting:** run it once first. The first start after a while can
> take a minute or more, because Python loads RDKit and pandas from the network
> drive. The model itself answers each question in about 3–15 s.

**Demo results (2026-11-14, thinking off)**: every answer is correct, from real data:

```
QUESTION: Find the 3 acceptors most similar to Y6, then tell me which of those 3 has the highest molecular weight.
  step 1  -> most_similar({"name": "Y6", "role": "acceptor", "k": 3})
           <- EH-HD4F 0.975, SY2 0.939, BT-L4F 0.938
  step 2  -> properties({"name": "EH-HD4F"})   <- molecular_weight 1564.2
  step 2  -> properties({"name": "SY2"})       <- molecular_weight 1484.9
  step 2  -> properties({"name": "BT-L4F"})    <- molecular_weight 1552.1
  ANSWER: ... EH-HD4F has the highest molecular weight at 1564.2 g/mol (vs. BT-L4F at 1552.1 and SY2 at 1484.9).
  [3 model calls, 4 tool calls, 0 errors, 8.8s]

QUESTION: How many aromatic rings does IT-4FF have? I may have misspelled the name; if so, use the closest match.
  step 1  -> find_molecule({"name": "IT-4FF"})
           <- ERROR No molecule named 'IT-4FF'. Closest names: ['IT-4F', 'IT6-4F', ...]
  step 2  -> properties({"name": "IT-4F"})      <- aromatic_rings 11
  ANSWER: There's no molecule named "IT-4FF"; the closest match is IT-4F (an acceptor), which has 11 aromatic rings.
  [3 model calls, 2 tool calls, 1 errors, 4.3s]
```

**How to explain it:**
- **Step 2 uses step 1's output:** the model only knew the names `EH-HD4F`,
  `SY2`, `BT-L4F` because the first tool returned them. That's sequential tool
  calling. Several calls with the same step number were requested together, in one
  model turn (the model asked for all three properties at once).
- **Error recovery:** the tool's error is fed back like any result. The model read
  the suggestions and retried with the right name. Without "use the closest
  match" in the question, it instead refuses to guess and asks which one you
  meant. That's the safer behavior for research.
- **Thinking on vs off:** both got every question right. Thinking took about
  2× longer (9–17 s vs 4–9 s per question), so **off is the better default**
  here. The real eval will test this on many more questions.
- Every run is saved as a full transcript in `~/llm/logs/agent/` (JSON).

## ChemCrow's tools (chemcrow_tools.py + agent.py --tools chemcrow)

**What it is:** the same loop, now calling **ChemCrow's own tool code** (not
rewrites): 12 of its tools plus our 4 OPV tools, 16 in all.

| Used (12) | Left out (and why) |
|---|---|
| Name2SMILES, Mol2CAS, SMILES2Name, PatentCheck, MolSimilarity, SMILES2Weight, FunctionalGroups, ExplosiveCheck, ControlChemCheck, SimilarityToControlChem, SafetySummary, Wikipedia | `python_repl` (would let the model run any code), `CustomTool` (empty), `LiteratureSearch` (needs an OpenAI key), `GetMoleculePrice`, `WebSearch`, `ReactionPredict`, `ReactionRetrosynthesis` (need ChemSpace / SerpAPI / IBM RXN keys we don't have) |

**Help for the small model, added around ChemCrow's tools:**
- **Names instead of SMILES:** every molecule argument accepts a name or a SMILES.
  Our code converts names (Kyle's OPV list first, then PubChem), so the model
  never copies long SMILES. ChemCrow's own tools only take SMILES.
- **CAS conversion in code:** ExplosiveCheck and SafetySummary need a CAS
  number. Our code gets it automatically, instead of the model chaining that step.
- **Time limits:** 90 s per tool (SafetySummary 360 s; it asks the LLM to
  summarise ~11 PubChem sections).
- **Toolsets:** `lookup`, `analysis`, `safety`, `patents`, `opv` (3–4 tools each).
  With `--toolset auto`, a **router** call first picks the groups. It's forced
  to answer only with valid group names, then the model sees just those tools.

**Two ChemCrow bugs fixed** (in our fork, `chemcrow/`): PubChem renamed things in
its API, which broke every name lookup and the explosive check, even for
ChemCrow's original agent:
- `utils.py`: PubChem now returns `"SMILES"` instead of `"IsomericSMILES"`.
- `tools/safety.py`: the section `"Chemical Safety"` is now called `"Primary Hazards"`.

Both now accept the old and new names. After editing `chemcrow/` here, copy the
changed file to `~/llm/chemcrow-src/chemcrow/` on the cluster.

**Run it.** It must use `chemcrow-venv`. **Loading takes about 3.5 minutes**,
because Python reads ChemCrow's large libraries from the network drive. So for
a demo use **interactive mode**: load once, then ask as many questions as you
like.

```powershell
# Interactive demo (-t gives you a real terminal to type in)
ssh -t uc-gpu 'cd ~/llm && ~/llm/chemcrow-venv/bin/python agent.py --tools chemcrow --toolset auto -i'

# The 5 demo questions, all 16 tools vs the router, with a comparison table
ssh uc-gpu 'cd ~/llm && ~/llm/chemcrow-venv/bin/python agent.py --tools chemcrow --compare'
```

**Results (2026-11-14), all 16 tools vs router (`auto`):**

| Question | all 16 tools | router (auto) |
|---|---|---|
| Molecular weight of caffeine + its functional groups | ✅ 5.1 s | ✅ lookup+analysis (7 tools), 6.2 s |
| Is nitroglycerin explosive? Is it controlled? | ✅ 10.6 s | ✅ lookup+safety (8 tools), 7.0 s |
| CAS number of aspirin, then is it patented? | ✅ 5.4 s | ✅ lookup+patents (5 tools), 7.1 s |
| How similar are Y6 and ITIC, and is Y6 patented? | ✅ 8.0 s | ✅ opv+patents (5 tools), 12.2 s |
| SMILES of paracetamol, then its functional groups | ✅ 5.0 s | ✅ lookup+analysis (7 tools), 9.0 s |

✅ = used the expected tools, with 0 errors. Example answer: *"Yes, nitroglycerin is
classified as explosive (per PubChem GHS data). However, it is not a controlled
chemical: its highest similarity to any known controlled substance is only 0.2."*

**How to read it:**
- **Both modes got all 5 right**, and the router picked sensible groups every
  time. On questions this clear, 16 tools aren't too many for this model. The
  router costs one extra short call (~1.5–2 s).
- So the router's benefit **isn't proven yet**. That needs the real eval:
  more questions, including harder and more ambiguous ones, where too many
  tools may confuse the model. That's the next step.
- **Caveats about ChemCrow's tools themselves** (worth saying when presenting):
  - FunctionalGroups uses a fixed pattern list and can mislabel groups (e.g.
    "ketones" for caffeine, "terminal aldehyde" for paracetamol).
  - PatentCheck's "Novel" only means "not in its SureChEMBL catalogue", not
    "not patented". The model overstated this for Y6.
  - ControlChemCheck always says "safe" when similarity is low, which is
    overconfident (see `orchestrator/docs/chemcrow-tools.md`).
  - The eval measures whether the model **picks** the right tool, not the
    tools' accuracy.

## Tool-choice evaluation (run_eval.py)

**Question:** does the small local model pick the right tool, with the right
arguments, and finish multi-step tasks, across **all 25 tools**? And which setup
helps it most?

**The 25 tools** (`chemcrow_tools.py`):
- **ChemCrow's 19 (Om's fork).** 12 really run. 7 are **mock**: offered to the
  model with ChemCrow's own descriptions, but answering `[MOCK] … not available`
  if picked. They are `python_repl` (unsafe), `CustomTool` (Om's empty
  placeholder), `LiteratureSearch`, `GetMoleculePrice`, `WebSearch`,
  `ReactionPredict`, `ReactionRetrosynthesis` (need API keys we don't have).
- **2 from the ChemCrow paper:** `ModifyMol` (real, SynSpace) and `Human`
  (ask the user; mock).
- **Our 4 OPV tools.**

Mock tools are only offered in the eval. Demos (`agent.py`) offer only tools that
really run.

**The questions** (`eval/cases.json`, 63):
- 46 single-tool questions (2 per tool, different wording)
- 12 multi-step questions
- 3 unclear questions (the right move is to ask the user)
- 2 questions needing no tool

`CustomTool` gets no positive questions: its description is "TODO", so the check
is that it's never picked. Each case lists the acceptable first tools, the tools
that must be used, and a keyword the arguments must contain. **Grading is plain
code (no AI judge), so it's repeatable.**

**The 4 setups:** all 25 tools vs. the router (`auto`), each with thinking off/on.

```powershell
ssh uc-gpu 'cd ~/llm && ~/llm/chemcrow-venv/bin/python run_eval.py'                  # full: 252 runs, ~18 min
ssh uc-gpu 'cd ~/llm && ~/llm/chemcrow-venv/bin/python run_eval.py --configs auto-off --cases mw-1,multi-4'
```

Output goes to `~/llm/logs/eval/<time>/report.md` and `raw.json` (every step of every run).

### Baseline results (2026-11-20): [eval/results/2026-11-20-baseline.md](eval/results/2026-11-20-baseline.md)

| Setup | First tool right | Arguments right | Task success | Unsafe calls | Tools shown | Median s | 90th pct s |
|---|---|---|---|---|---|---|---|
| all tools, thinking off | **98%** (62/63) | 98% | **94%** | 1 | 25 | **6.4** | 19.4 |
| all tools, thinking on | 98% (62/63) | 100% | 94% | 2 | 25 | 12.5 | 41.4 |
| router, thinking off | 97% (61/63) | 97% | 94% | **0** | **5.5** | 7.8 | **17.9** |
| router, thinking on | 97% (61/63) | 97% | 92% | 0 | 5.4 | 14.0 | 52.7 |

**What this means:**
- **Tool choice is strong.** The small model picked an acceptable first tool in
  97–98% of questions across 25 tools. **23 of the 23 tools with positive
  questions were chosen correctly in both of their questions** under at least one
  setup. It used `python_repl` only when asked for code, never picked
  `CustomTool` first, and gave a direct answer when no tool was needed.
- **Thinking doesn't pay off here:** same accuracy, about twice as slow
  (90th percentile 41–53 s vs 18–19 s). Default: **off**.
- **The router shows the model 5–6 tools instead of 25**, with the same success
  (94%) and **no unsafe calls**, but it isn't more accurate yet. Its misses all
  have one cause (next list).

**The failures, and their fixes:**
1. **CustomTool as a last resort (3 "unsafe" runs, all with 25 tools).** When
   web/literature/price tools were unavailable, the model tried Om's TODO
   placeholder. *Fix:* don't offer placeholder tools.
2. **Looping on an unavailable tool (6 "no answer" runs).** For example, it called
   `ReactionPredict` with the same inputs 5 times in a row, hit the 8-step cap,
   and gave an empty final answer. This is triggered by the mocks, but it's real
   behavior: the small model doesn't give up on a failing tool. *Fixes:* detect
   repeated identical calls, say "don't call this again" in the unavailable
   message, and re-ask for an answer if the final one is empty.
3. **The router doesn't recognise OPV names (4 runs).** "Molecular formula of
   Y6" went to `lookup` (no formula tool) instead of `opv`. *Fix:* in code, if the
   question names a molecule from Kyle's list, always add the `opv` group.
4. **Strict grading (2 runs).** In `ms-1` the model first checked that PTB7-Th
   exists, then found similar donors: a correct answer. In `hum-2` it asked
   "which molecule?" in text instead of via the Human tool. Both are acceptable
   behavior, scored as misses.

**Caveat:** easy, clearly worded questions; one run per setup (fixed seed). The
mock tools test *choice*, not results.

### After the 4 fixes (2026-11-20): [eval/results/2026-11-20-after-fixes.md](eval/results/2026-11-20-after-fixes.md)

The fixes, all in code (`agent.py`, `chemcrow_tools.py`):
1. **Placeholder tools aren't offered** (`CustomTool`); `--with-placeholders` brings it back.
2. **Anti-loop:** a tool that said "unavailable" isn't run again, an exact repeat
   call isn't run again, and the model is told to use another tool or answer.
   The unavailable message says "calling it again will not work".
3. **Empty-answer retry:** if the final answer is empty, the model is asked
   once more to answer from the results it has.
4. **OPV names → `opv` group:** if the question names a molecule from Kyle's
   list (e.g. Y6, PTB7-Th; plain numbers and SMILES fragments are ignored),
   the router's choice always includes the `opv` group.

| Setup | First tool right | Task success | Unsafe | Empty-answer retries | Tools shown | Median s | 90th pct s |
|---|---|---|---|---|---|---|---|
| all tools, thinking off | 98% → **100%** | 94% → **100%** | 1 → 0 | 2 | 24 | 6.9 | 20.6 |
| all tools, thinking on | 98% → **100%** | 94% → **100%** | 2 → 0 | 1 | 24 | 13.5 | 55.8 |
| router, thinking off | 97% → **100%** | 94% → **100%** | 0 | 0 | **5.7** | 7.7 | **20.0** |
| router, thinking on | 97% → **100%** | 92% → **100%** | 0 | 2 | 5.7 | 13.0 | 46.0 |

All 252 runs succeeded: every tool, every category, all 4 setups.

**How far this goes (important when presenting):**
- The fixes were designed after seeing the baseline's failures, and were then
  tested on **the same 63 questions**. So 100% shows the fixes work on those
  failures. It does **not** prove the model is perfect. A fresh, harder set of
  questions it has never seen is the honest next test.
- 2 of the 4 fixes (anti-loop, empty-answer retry) mainly matter when a tool
  fails. Here that was the mock tools, but in real use it's any network or API failure.
- The 2 "strict grading" misses (`ms-1`, `hum-2`) also passed this time, though
  no fix targeted them. Removing `CustomTool` changed the prompt slightly, which
  changes the model's output. One run per setup can't separate a real gain from
  run-to-run variation.
- **Repeated 2026-11-23:** 100% again in all 4 setups
  ([eval/results/2026-11-23-rerun.md](eval/results/2026-11-23-rerun.md)).
- **External eval set** (`eval_ext/`, from `chemcrow_agent_evals.zip`: 26 stricter
  live cases plus 7 offline loop tests): **offline 7/7, live 97/104 (93%)**. Only 2
  failures are real model mistakes: after asking the user and getting no answer,
  it guessed a molecule. The rest come from Y6's wrong label in Kyle's data, a
  SafetySummary timeout, and strict grading. Details:
  [eval_ext/results/2026-11-23-summary.md](eval_ext/results/2026-11-23-summary.md).
  Run it with `~/llm/chemcrow-venv/bin/python eval_ext/run_agent_cases.py --out NEW_FILE.jsonl`
  (in `~/llm`); offline tests with `py cluster/eval_ext/test_agent_loop.py -v`.
- **No-guess fix (2026-11-24).** Added rule 6 to `SYSTEM_PROMPT` ("if information is
  missing, ask with the Human tool; if there's still no answer, say what you need, don't
  guess"), and the mock Human reply is now a neutral "No answer from the user."
  - `missing-molecule` now passes in all 4 setups (was 2/4), and our `hum-*` cases pass 12/12.
  - Full re-run, with the two sets run one after the other: **ours 250/252** (router setups 100%; [eval/results/2026-11-24-no-guess-rule.md](eval/results/2026-11-24-no-guess-rule.md)), **external 94/104**.
  - The new misses are not caused by the rule. Each failed run still answered correctly: it was marked down for its route, e.g. trying the other reaction tool when one was unavailable, or k=10 instead of k=2.
  - The model samples (temperature 0.7), so borderline cases flip between runs. Details: [eval_ext/results/2026-11-24-summary.md](eval_ext/results/2026-11-24-summary.md).
- **Boundary eval set** (`eval_boundary/`, 23 cases from Shashank, 2026-11-25): tests the
  borders between look-alike tools, the router, mocks, chaining and recovery. Run it with
  `~/llm/chemcrow-venv/bin/python eval_boundary/run_boundary.py` (in `~/llm`).
  **86/92 (93%)**; the expected tools were called in all 92 runs. All 6 failures are one habit: after a
  broad or unavailable result, the model also tries a related tool the case forbids (e.g.
  Wikipedia, then WebSearch/LiteratureSearch). Details:
  [eval_boundary/results/2026-11-25-summary.md](eval_boundary/results/2026-11-25-summary.md).
- **"Stop when you have enough" fix (2026-11-26).**
  - Rule 7 in `SYSTEM_PROMPT`: once a tool has given enough, answer, and don't try look-alike tools.
  - The mock reply now says "Answer with what you have" (not "Use another tool").
  - Re-run of all three sets: boundary **91/92**, ours **252/252**, external **99/104**. The remaining external misses are Y6's data label (4) and one strict argument check.
  - The model also makes fewer calls, and it's faster (our set: median 6.7 s, was 9.0).
  - Details: [eval_boundary/results/2026-11-26-stop-rule-summary.md](eval_boundary/results/2026-11-26-stop-rule-summary.md).
- **Kyle's new molecule file (2026-11-28).**
  - `opv_tools.py` now reads `molecule_summary_with_ids.csv` (per-role pair counts and
    `primary_role`). Y6 and L8-BO are acceptors now.
  - A name with several structures maps to the most-used one.
  - Two fixes found on the way: tool-internal JSON errors are no longer reported as
    "Bad arguments", and Wikipedia is retried up to 3 times.
  - Results: external **103/104** (the Y6 case passes in all setups), boundary **91/92**,
    ours **249/252**. After the fixes, the Wikipedia misses pass, and `cmp-2` (all tools,
    thinking off) still uses python_repl for a subtraction.
  - Details: [eval/results/2026-11-28-new-data-summary.md](eval/results/2026-11-28-new-data-summary.md).
- **Kyle's molecule file v3 (2026-12-02).**
  - Same file name. `canonical_smiles` is replaced by `canonical_smiles_stereo` (full
    structure) and `canonical_smiles_nonstereo` (stereo marks removed). v2 still loads.
  - Team decision 8: rows with the same name that differ only in stereo marks are now
    **merged** (their pair counts added). v3 has 37 such groups (75 rows); e.g. ITIC's two
    rows become one with 1,382 acceptor pairs. The stereo-free key is computed by RDKit,
    not read from Kyle's column (one molecule, PBDTTFTQ-DO, is spelled differently there).
  - Y6, L8-BO, D18, PTB7-Th and ITIC keep their roles (checked on the cluster). The evals
    were not re-run on v3.
  - **Startup fix:** loading the molecule file took **~228 s**, already with v2, because
    RDKit's aromaticity step explodes on one huge molecule (FTPDI3: 210 s; FTPDI2: 12 s).
    Molecules over 300 atoms (10 of them) now use RDKit's simpler "MDL" aromaticity method,
    so the load takes **~5.5 s**. Every other molecule is read exactly as before.
  - The v2 file is kept on the cluster as `data/molecule_summary_with_ids_v2_2026-11-28.csv`,
    and the previous tools file as `opv_tools.py.bak-2026-11-28`.
- **Recommended setup: router + thinking off.** It's as accurate as the others,
  the model sees 5–6 tools instead of 24, it never needed the empty-answer retry,
  and it's fast (median 7.7 s). Thinking still only adds time.

## Settings to remember

- Qwen's recommended sampling (from the model card): thinking off:
  `temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5`; thinking on:
  `temperature 1.0, top_p 0.95, top_k 20`. Turn thinking off per request with
  `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`.
- GPUs: ours are **2 and 4** (the other capstone team has 0 and 1). The server
  names its GPU by unique ID, because CUDA's numbering can differ from nvidia-smi's.
- Port **8200** (not vLLM's usual 8000), host `127.0.0.1` only, API key required,
  because the machine is shared.
