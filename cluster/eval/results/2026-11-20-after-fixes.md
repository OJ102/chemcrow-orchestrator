# Tool-choice evaluation

63 questions x 4 setups = 252 runs. Model: qwen3.8-27b. Generated 2026-11-20 21:53.

## Summary per setup

| Setup | First tool right | Arguments right | Task success | Router right | Unsafe calls | Empty-answer retries | Avg tools shown | Avg model calls | Avg tool errors | Median s | 90th pct s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all-off | 100% (63/63) | 100% (58/58) | 100% (63/63) | n/a | 0 | 2 | 24.0 | 2.9 | 0.14 | 6.9 | 20.6 |
| all-think | 100% (63/63) | 100% (58/58) | 100% (63/63) | n/a | 0 | 1 | 24.0 | 2.8 | 0.05 | 13.5 | 55.8 |
| auto-off | 100% (63/63) | 100% (58/58) | 100% (63/63) | 100% (63/63) | 0 | 0 | 5.7 | 3.5 | 0.05 | 7.7 | 20.0 |
| auto-think | 100% (63/63) | 100% (58/58) | 100% (63/63) | 100% (63/63) | 0 | 2 | 5.7 | 3.6 | 0.05 | 13.0 | 46.0 |

## Task success per category

| Category | all-off | all-think | auto-off | auto-think |
|---|---|---|---|---|
| single | 100% (46/46) | 100% (46/46) | 100% (46/46) | 100% (46/46) |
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
| properties | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| python_repl | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |

## Every mistake

| Setup | Case | Question | Expected first | Got first | Required missing | Router | Note |
|---|---|---|---|---|---|---|---|
