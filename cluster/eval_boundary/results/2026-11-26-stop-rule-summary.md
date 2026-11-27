# "Stop when you have enough" fix: all three sets re-run (2026-11-26)

## What changed

1. **Rule 7 in `SYSTEM_PROMPT`** (`cluster/agent.py`): "Once a tool has given enough for a
   brief answer, answer. Do not search again with similar tools, and do not swap to a
   different tool than the one the user asked for."
2. **Mock tool reply** (`cluster/chemcrow_tools.py`): "...Answer with what you have, and say
   that this tool was unavailable." It used to say "Use another tool, or answer with what
   you have".

The three sets ran one after the other (boundary, then ours, then the external one), so
the GPU wasn't shared.

## Results

| Set | Before the fix | After |
|---|---|---|
| Offline loop tests | 7/7 | 7/7 |
| Boundary (23 cases × 4) | 86/92 | **91/92** ([report](2026-11-26-stop-rule-report.md)) |
| Ours (63 cases × 4) | 250/252 | **252/252** ([report](../../eval/results/2026-11-26-stop-rule.md)) |
| External (26 cases × 4) | 94/104 | **99/104** ([log](../../eval_ext/results/2026-11-26-run.log)) |

**Fewer calls and faster:** in our set (all tools, thinking off) the model made 2.2
calls per question instead of 2.9, and the median time dropped from 9.0 s to 6.7 s. The
whole of our set took 825 s instead of 1277 s.

## What still fails

| Set | Case | Runs | Why |
|---|---|---|---|
| Boundary | `boundary_wikipedia_background` | 1 (all tools, thinking off) | Still searched further after a broad Wikipedia page (was 4/4 setups) |
| External | `opv-catalog-identity` | 4 | Y6 is labelled donor in Kyle's file: a **data** issue, not the model |
| External | `opv-rank-donors` | 1 | Asked `most_similar` for more than k=2, then reported the right 2: **strict argument check** |

Every reaction-tool case now passes: when a tool is unavailable, the model says so and
answers, instead of trying the look-alike tool.

Caveat: these are single runs at temperature 0.7, and the rule was written after seeing
these cases. A fresh set of questions it hasn't seen is still the honest next test.
