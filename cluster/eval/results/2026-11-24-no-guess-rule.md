# Tool-choice evaluation

63 questions x 4 setups = 252 runs. Model: qwen3.8-27b. Generated 2026-11-24 23:46.

## Summary per setup

| Setup | First tool right | Arguments right | Task success | Router right | Unsafe calls | Empty-answer retries | Avg tools shown | Avg model calls | Avg tool errors | Median s | 90th pct s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all-off | 100% (63/63) | 100% (58/58) | 98% (62/63) | n/a | 1 | 0 | 24.0 | 2.9 | 0.08 | 9.0 | 33.5 |
| all-think | 98% (62/63) | 98% (57/58) | 98% (62/63) | n/a | 0 | 0 | 24.0 | 2.7 | 0.06 | 18.9 | 61.7 |
| auto-off | 100% (63/63) | 100% (58/58) | 100% (63/63) | 100% (63/63) | 0 | 0 | 5.6 | 3.4 | 0.08 | 10.1 | 26.9 |
| auto-think | 100% (63/63) | 100% (58/58) | 100% (63/63) | 100% (63/63) | 0 | 0 | 5.7 | 3.5 | 0.05 | 17.5 | 45.6 |

## Task success per category

| Category | all-off | all-think | auto-off | auto-think |
|---|---|---|---|---|
| single | 98% (45/46) | 98% (45/46) | 100% (46/46) | 100% (46/46) |
| multi | 100% (12/12) | 100% (12/12) | 100% (12/12) | 100% (12/12) |
| ambiguous | 100% (3/3) | 100% (3/3) | 100% (3/3) | 100% (3/3) |
| no_tool | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |

## First-tool accuracy per tool (single-tool questions, 2 each)

| Expected tool | all-off | all-think | auto-off | auto-think |
|---|---|---|---|---|
| ControlChemCheck | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| ExplosiveCheck | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| FunctionalGroups | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| GetMoleculePrice | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| LiteratureSearch | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| ModifyMol | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| Mol2CAS | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| MolSimilarity | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| Name2SMILES | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| PatentCheck | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| ReactionPredict | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| ReactionRetrosynthesis | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| SMILES2Name | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| SMILES2Weight | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| SafetySummary | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| SimilarityToControlChem | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| WebSearch | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| Wikipedia | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| compare | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| find_molecule | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| most_similar | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| properties | 100% (2/2) | 50% (1/2) | 100% (2/2) | 100% (2/2) |
| python_repl | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |

## Every mistake

| Setup | Case | Question | Expected first | Got first | Required missing | Router | Note |
|---|---|---|---|---|---|---|---|
| all-off | cmp-2 | What is the molecular weight difference between D18 and PBDB | compare, properties, SMILES2Weight | properties, properties | - | - | unsafe call |
| all-think | prop-1 | How many rotatable bonds does D18 have? | properties | find_molecule | - | - |  |
