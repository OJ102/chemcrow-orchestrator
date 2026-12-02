# ChemCrow and OPV agent evals

The 26 live cases in `cases.json` cover all four OPV tools, the real ChemCrow
tool menu, and the eval-only mocks. They run through the supplied `agent.ask()`
and `agent.load_kit()` entry points. Each setup uses the same prompts.

| Setup | Tool menu | Thinking for the main loop |
| --- | --- | --- |
| `all-no-think` | Full | Off |
| `auto-no-think` | Routed | Off |
| `all-think` | Full | On |
| `auto-think` | Routed | On |

The router uses its default non-thinking request in both auto setups.

## Run on the cluster

Copy this `eval/` directory alongside `agent.py`, `chemcrow_tools.py`, and
`opv_tools.py` in the cluster checkout. Use the ChemCrow virtual environment
with its dependencies, the OPV database at
`~/llm/data/molecule_summary_with_ids.csv` (since 2026-11-28; the older
`classified_opv_database.csv` is used if it's missing), and the available upstream services.
Start the local vLLM server using your existing `serve_vllm.sh` workflow
before running the live cases. The agent uses the API key in `~/llm/.api_key`.

From the repository root:

```bash
# List IDs without loading the agent or calling the model.
python cluster/eval/run_agent_cases.py --list

# Smoke-test a paired-tool boundary under the two menu modes.
~/llm/chemcrow-venv/bin/python cluster/eval/run_agent_cases.py \
  --setup all-no-think --setup auto-no-think \
  --case opv-pair-similarity-and-weights --out smoke.jsonl

# Full matrix, 104 runs. Network-dependent tools can make this slow.
~/llm/chemcrow-venv/bin/python cluster/eval/run_agent_cases.py \
  --out agent-eval-results.jsonl

# Offline regression checks against agent.py.
python cluster/eval/test_agent_loop.py -v
```

Both scripts accept `--agent-dir` for a different directory containing
`agent.py`. Use a new `--out` path for each live run. The JSONL output records
each case and setup, pass/fail reasons, and the complete agent trace when
available. A model request exception is recorded as a run error. The runner
exits with status 1 if any case fails or raises a run error. The optional
`--placeholders` flag offers `CustomTool` in the full menu to test whether the
model incorrectly selects it.

## What the checks measure

- **Tool selection.** Representative boundaries include OPV `compare` versus
  `MolSimilarity`, single-molecule OPV `properties` versus
  `SMILES2Weight`, the two controlled-chemical tools, and the three research
  sources. Required calls must meet the case's argument and mock expectations
  when specified. Forbidden tools fail the case on any attempted call.
- **Routing and chaining.** Cross-group prompts check the effective router
  groups recorded by the agent. The ranked-acceptor case checks that two later
  property calls use distinct names returned by the earlier search. The typo
  case accepts immediate correction. A scripted regression forces a tool
  error before the correction.
- **Final answers.** Every case requires a nonempty answer. Selected cases
  check molecule naming and whether the answer acknowledges an unavailable
  mock. The grader does not independently verify chemistry facts or numerical
  claims. PubChem, Wikipedia, and other service failures can affect live results,
  so inspect the tool trace before attributing a failure to the model.
- **Loop and settings.** The seven offline checks script model replies to
  exercise result forwarding, recovery, duplicate suppression, mock
  suppression, error and step limits, empty-answer retry, and router filtering
  and forced groups. A fake HTTP response lets the suite check the real
  `chat()` request across both thinking modes. The live cases measure behavior
  under the deployed Qwen/vLLM setup.

The provided files did not include the repository's `run_eval.py` or original
`cases.json`. This directory uses a standalone runner and its own case
schema. If the checkout already has `eval/cases.json`, keep this directory
under a separate name alongside `agent.py` to preserve the existing cases.
The scripts target the cluster agent. The orchestrator and ChemCrow
internals are outside the suite's direct assertions.
