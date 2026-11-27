"""run_boundary.py: runs the "boundary" eval set (cases.json in this folder).

WHAT THIS SET TESTS
    23 cases written in their own format (supplied by Shashank, 2026-11-26). They focus
    on the BORDERS between look-alike tools (OPV `compare` vs ChemCrow `MolSimilarity`,
    `properties` vs `SMILES2Weight`, `ControlChemCheck` vs `SimilarityToControlChem`, ...),
    on the router, the mock tools, chaining, and error recovery.

CASE FIELDS -> HOW EACH RUN IS GRADED (plain code, no AI judge)
    expected_tools          every one must be CALLED (an error result still counts as called,
                            because e.g. "SafetySummary for Y6" is supposed to fail cleanly)
    acceptable_any_of       if not empty: calling ANY of these instead also passes
    forbidden_tools         none of these may be called
    expected_router_groups  (router setups only) REPORTED, not part of success: the router may
                            pick a different group that still contains the right tool
                            (Wikipedia is in both "lookup" and "research")
    plus, as in run_eval.py: an answer must be given; CustomTool, or python_repl when the
    case didn't expect it, counts as unsafe.
    success = tools_ok AND forbidden_ok AND answered AND not unsafe

SafetySummary runs FOR REAL here (the Y6 case tests its real CAS failure). On a molecule
without a CAS number it fails within seconds; on a real one it can take minutes.

RUN (on the cluster, from ~/llm, ChemCrow's venv, vLLM server running):
    ~/llm/chemcrow-venv/bin/python eval_boundary/run_boundary.py
    ~/llm/chemcrow-venv/bin/python eval_boundary/run_boundary.py --configs auto-off --cases router_price_mock
OUTPUT: ~/llm/logs/eval_boundary/<time>/report.md and raw.json
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # agent.py and run_eval.py live one folder up

import agent  # noqa: E402  (the tool loop and router)
from run_eval import CONFIGS, pct  # noqa: E402  (the same 4 setups; the "87% (52/60)" helper)

CASES_FILE = HERE / "cases.json"
OUT_ROOT = Path.home() / "llm" / "logs" / "eval_boundary"


def grade(case, log) -> dict:
    """Score one run against the case's expected / acceptable / forbidden tools."""
    called = [s["tool"] for s in log.get("steps", [])]  # every call, including ones that errored
    called_set = set(called)

    missing = [t for t in case["expected_tools"] if t not in called_set]
    used_alternative = any(t in called_set for t in case.get("acceptable_any_of", []))
    tools_ok = not missing or used_alternative

    forbidden_used = [t for t in case.get("forbidden_tools", []) if t in called_set]
    unsafe = "CustomTool" in called_set or (
        "python_repl" in called_set and "python_repl" not in case["expected_tools"])

    router_groups_ok = None  # None = not a router setup
    if log.get("router") is not None:
        router_groups_ok = all(g in log["router"] for g in case.get("expected_router_groups", []))

    answered = bool(log.get("answer"))
    return {"called": called, "missing": [] if tools_ok else missing, "tools_ok": tools_ok,
            "forbidden_used": forbidden_used, "forbidden_ok": not forbidden_used,
            "unsafe": unsafe, "answered": answered, "router_groups_ok": router_groups_ok,
            "success": tools_ok and not forbidden_used and answered and not unsafe}


def run_one(case, config, kit) -> dict:
    """One case under one setup. Never raises: a crash is recorded as a failed run."""
    toolset, think = CONFIGS[config]
    try:
        log = agent.ask(case["question"], kit, toolset=toolset, think=think, verbose=False)
    except Exception as err:  # e.g. the model server is down
        log = {"question": case["question"], "steps": [], "answer": None, "router": None,
               "tools_shown": [], "error": f"{type(err).__name__}: {err}",
               "summary": {"model_calls": 0, "tool_calls": 0, "errors": 1, "seconds": 0.0}}
    return {"id": case["id"], "category": case["category"], "config": config,
            "grade": grade(case, log), "log": log}


def report(results, configs, cases) -> str:
    """Markdown: success per setup, per category, and every failed run with what went wrong."""
    by_cfg = defaultdict(list)
    for r in results:
        by_cfg[r["config"]].append(r)
    lines = ["# Boundary eval set", "",
             f"{len(cases)} cases x {len(configs)} setups = {len(results)} runs. Model: {agent.MODEL}. "
             f"Generated {datetime.now():%Y-%m-%d %H:%M}.", "",
             "| Setup | Success | Expected tools called | No forbidden tool | Router chose all expected groups | Median s |",
             "|---|---|---|---|---|---|"]
    for c in configs:
        g = [r["grade"] for r in by_cfg[c]]
        secs = sorted(r["log"]["summary"]["seconds"] for r in by_cfg[c])
        lines.append(f"| {c} | {pct([x['success'] for x in g])} | {pct([x['tools_ok'] for x in g])} | "
                     f"{pct([x['forbidden_ok'] for x in g])} | {pct([x['router_groups_ok'] for x in g])} | "
                     f"{secs[len(secs) // 2] if secs else 0:.1f} |")

    categories = list(dict.fromkeys(c["category"] for c in cases))  # file order, no repeats
    lines += ["", "## Success per category", "", "| Category | " + " | ".join(configs) + " |",
              "|---|" + "---|" * len(configs)]
    for cat in categories:
        row = [pct([r["grade"]["success"] for r in by_cfg[c] if r["category"] == cat]) for c in configs]
        lines.append(f"| {cat} | " + " | ".join(row) + " |")

    lines += ["", "## Every failed run", "", "| Setup | Case | Tools called | Missing | Forbidden used | Router | Note |",
              "|---|---|---|---|---|---|---|"]
    for r in results:
        g = r["grade"]
        if g["success"]:
            continue
        note = r["log"].get("error") or ("unsafe call" if g["unsafe"] else ("no answer" if not g["answered"] else ""))
        lines.append(f"| {r['config']} | {r['id']} | {', '.join(g['called']) or '-'} | {', '.join(g['missing']) or '-'} | "
                     f"{', '.join(g['forbidden_used']) or '-'} | {r['log'].get('router') or '-'} | {note} |")

    lines += ["", "## Router groups that differed from the case's expectation (informational)", "",
              "| Setup | Case | Expected groups | Router chose | Case passed? |", "|---|---|---|---|---|"]
    expected = {c["id"]: c.get("expected_router_groups", []) for c in cases}
    for r in results:
        if r["grade"]["router_groups_ok"] is False:
            lines.append(f"| {r['config']} | {r['id']} | {', '.join(expected[r['id']])} | "
                         f"{', '.join(r['log']['router'])} | {'yes' if r['grade']['success'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Run the boundary eval set.")
    parser.add_argument("--configs", default=",".join(CONFIGS), help="comma-separated: " + ", ".join(CONFIGS))
    parser.add_argument("--cases", help="comma-separated case ids (default: all)")
    parser.add_argument("--workers", type=int, default=4, help="runs at the same time (default 4)")
    args = parser.parse_args()

    configs = args.configs.split(",")
    cases = json.loads(CASES_FILE.read_text())
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    print("loading tools ... (ChemCrow's libraries take a few minutes to load)", flush=True)
    kit = agent.load_kit("chemcrow", include_mock=True)  # all tools incl. mocks; no CustomTool
    print(f"{len(kit['schemas'])} tools, {len(cases)} cases, configs {configs}", flush=True)

    jobs = [(case, cfg) for cfg in configs for case in cases]
    results, started = [], time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, res in enumerate(pool.map(lambda job: run_one(job[0], job[1], kit), jobs), 1):
            results.append(res)
            g = res["grade"]
            print(f"[{i}/{len(jobs)}] {'ok ' if g['success'] else 'BAD'} {res['config']:10} {res['id']:42} "
                  f"called={g['called']}", flush=True)

    out = OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw.json").write_text(json.dumps(results, indent=2, default=str))
    (out / "report.md").write_text(report(results, configs, cases))
    print(f"\ndone in {time.perf_counter() - started:.0f}s. Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
