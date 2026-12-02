# Boundary eval set

23 cases x 4 setups = 92 runs. Model: qwen3.8-27b. Generated 2026-11-28 06:00.

| Setup | Success | Expected tools called | No forbidden tool | Router chose all expected groups | Median s |
|---|---|---|---|---|---|
| all-off | 100% (23/23) | 100% (23/23) | 100% (23/23) | n/a | 6.4 |
| all-think | 100% (23/23) | 100% (23/23) | 100% (23/23) | n/a | 14.5 |
| auto-off | 96% (22/23) | 100% (23/23) | 96% (22/23) | 100% (23/23) | 8.4 |
| auto-think | 100% (23/23) | 100% (23/23) | 100% (23/23) | 100% (23/23) | 12.7 |

## Success per category

| Category | all-off | all-think | auto-off | auto-think |
|---|---|---|---|---|
| tool_boundary | 100% (10/10) | 100% (10/10) | 90% (9/10) | 100% (10/10) |
| router_and_opv_names | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| router_coverage | 100% (1/1) | 100% (1/1) | 100% (1/1) | 100% (1/1) |
| mock_and_antiloop | 100% (4/4) | 100% (4/4) | 100% (4/4) | 100% (4/4) |
| clarification | 100% (1/1) | 100% (1/1) | 100% (1/1) | 100% (1/1) |
| multi_step_loop | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| error_recovery | 100% (2/2) | 100% (2/2) | 100% (2/2) | 100% (2/2) |
| real_tools_e2e | 100% (1/1) | 100% (1/1) | 100% (1/1) | 100% (1/1) |

## Every failed run

| Setup | Case | Tools called | Missing | Forbidden used | Router | Note |
|---|---|---|---|---|---|---|
| auto-off | boundary_wikipedia_background | Wikipedia, Wikipedia, WebSearch, LiteratureSearch | - | LiteratureSearch, WebSearch | ['research'] |  |

## Router groups that differed from the case's expectation (informational)

| Setup | Case | Expected groups | Router chose | Case passed? |
|---|---|---|---|---|
