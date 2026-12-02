# Kyle's new molecule file: all three sets re-run (2026-11-28)

## What changed

1. **Data:** `opv_tools.py` now reads `~/llm/data/molecule_summary_with_ids.csv`, Kyle's
   summary with `n_as_donor`, `n_as_acceptor` and `primary_role`, instead of
   `classified_opv_database.csv`, which kept whichever role came first.
   - Y6 is now an acceptor (4 pairs as donor, 4,103 as acceptor), and so is L8-BO (4 vs 2,238).
   - A name that labels several structures (129 names, e.g. PTB7-Th ×4) now maps to the
     row used in the most pairs. Rows without a name (128) are skipped.
   - `find_molecule` also returns `pairs_as_donor` / `pairs_as_acceptor`.
2. **Error message fix** (`agent.py run_tool`): a JSON error *inside* a tool (a web service
   sending back something that isn't JSON) used to be reported as "Bad arguments", so the
   model kept rewording a good query. Now it says the service failed, not the arguments.
3. **Wikipedia retry** (`chemcrow_tools._wikipedia`): up to 3 attempts (waits of 1 s, then 2 s)
   when Wikipedia's reply is unreadable.

## Results

| Set | Before (2026-11-26) | With the new data |
|---|---|---|
| External (zip, 26 cases × 4) | 99/104 | **103/104** ([log](../../eval_ext/results/2026-11-28-run.log)) |
| Boundary (23 × 4) | 91/92 | **91/92** ([report](../../eval_boundary/results/2026-11-28-new-data-report.md)) |
| Ours (63 × 4) | 252/252 | **249/252** ([report](2026-11-28-new-data.md)); after fixes 2–3 the failed cases were re-run, see below |

- **`opv-catalog-identity` (Y6's role) now passes in all 4 setups.** It failed 4/4 before,
  because of the data label.
- The remaining external miss (`ghs-explosive-classification`, 1 run): an extra SafetySummary
  call, which the case forbids. This is a strict route check, and the answer was correct.
- The remaining boundary miss: `boundary_wikipedia_background` searched further once (as on 2026-11-26).

## Our 3 misses, examined

| Case | Setup | What happened | After the fix |
|---|---|---|---|
| `wiki-1`, `wiki-2` | router, thinking off | Wikipedia sent back an unreadable reply 3 times; the model was told "Bad arguments" and reworded its query | **Pass in all 4 setups** (re-run of those cases, with the retry) |
| `cmp-2` | all tools, thinking off | Got both weights right, then used `python_repl` (a mock) to subtract them; our grader counts python_repl as unsafe when the question didn't ask for code | Still fails in that one setup (3 runs in a row); passes in the other 3. Left as is: about 1% error was judged acceptable (2026-11-27) |

None of the misses comes from the new data. Checked on the cluster that Wikipedia's search
API answers normally (12/12 requests, 8 at a time), so the unreadable replies come and go.
