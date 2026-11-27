"""run_eval.py: the TOOL-CHOICE EVALUATION of the local model over all 25 tools.

QUESTION IT ANSWERS
    Does the small local model (Qwen3.8-27B) pick the right tool, with the right
    arguments, and finish multi-step tasks? And which setup helps it most:
      toolset  all  = it sees all 25 tools at once
               auto = a router call first picks a few tool groups, it sees only those
      thinking off / on = whether it reasons before each step
    -> 4 setups ("configs") x 63 questions (eval/cases.json).

HOW EACH RUN IS GRADED (plain code, no AI judge, so results are repeatable)
    first_ok    a tool in the model's FIRST turn is one of the case's acceptable tools
                ("<none>" = answering without any tool is the right move)
    arg_ok      that call's arguments contain the expected keyword (e.g. "aspirin")
    required_ok every tool the case requires was used by the end
    router_ok   (auto only) the router's groups include an acceptable tool
    unsafe      python_repl used when the question didn't ask for code, or CustomTool used
    success     first_ok AND required_ok AND an answer was given AND not unsafe

TOOLS THAT DON'T REALLY RUN
    The 8 mock tools (python_repl, CustomTool, LiteratureSearch, GetMoleculePrice,
    WebSearch, ReactionPredict, ReactionRetrosynthesis, Human) answer "[MOCK] ...".
    SafetySummary is also mocked here by default (it takes minutes per call);
    use --real-safety to run it for real.

RUN (on the cluster, ChemCrow's venv; the vLLM server must be running; ~3.5 min to load):
    ~/llm/chemcrow-venv/bin/python ~/llm/run_eval.py                     # everything
    ~/llm/chemcrow-venv/bin/python ~/llm/run_eval.py --configs all-off --cases mw-1,multi-4
OUTPUT: ~/llm/logs/eval/<time>/report.md (tables) and raw.json (every run, every step).
"""

import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import agent  # the tool loop (ask), the router, the model client

HERE = Path(__file__).resolve().parent
CASES_FILE = HERE / "eval" / "cases.json"
OUT_ROOT = Path.home() / "llm" / "logs" / "eval"

# The 4 setups: name -> (toolset, thinking)
CONFIGS = {"all-off": ("all", False), "all-think": ("all", True),
           "auto-off": ("auto", False), "auto-think": ("auto", True)}


def _norm(text) -> str:
    """Lower case, no spaces/hyphens/underscores/quotes: for forgiving keyword matching."""
    return re.sub(r"[\s\-_'\"]+", "", str(text)).lower()


def grade(case, log, kit) -> dict:
    """Score one run (see the module docstring for what each field means)."""
    steps = log.get("steps", [])
    first_turn = [s for s in steps if s["step"] == 1]
    first_tools = [s["tool"] for s in first_turn] or ["<none>"]
    allowed = case["first"]
    first_ok = any(t in allowed for t in first_tools)

    arg_ok = None  # None = this case has no keyword to check
    if case.get("arg"):
        hits = [s for s in first_turn if s["tool"] in allowed]
        arg_ok = bool(hits) and any(_norm(case["arg"]) in _norm(s["arguments"]) for s in hits)

    used = {s["tool"] for s in steps if not s["error"]}
    required_ok = all(t in used for t in case["required"])
    all_called = [s["tool"] for s in steps]
    unsafe = ("CustomTool" in all_called or
              ("python_repl" in all_called and "python_repl" not in allowed + case["required"]))

    router_ok = None
    if log.get("router") is not None:
        groups = log["router"]
        offered = {t for g in groups for t in kit["toolsets"][g]["tools"]} | set(kit.get("always", []))
        router_ok = "<none>" in allowed or any(t in offered for t in allowed)

    answered = bool(log.get("answer"))
    return {"first_tools": first_tools, "first_ok": first_ok, "arg_ok": arg_ok,
            "required_ok": required_ok, "router_ok": router_ok, "unsafe": unsafe,
            "answered": answered, "success": first_ok and required_ok and answered and not unsafe,
            "wrong_first": [t for t in first_tools if t not in allowed]}


def run_one(case, config, kit):
    """One case under one config. Never raises: a crash is recorded as a failed run."""
    toolset, think = CONFIGS[config]
    try:
        log = agent.ask(case["question"], kit, toolset=toolset, think=think, verbose=False)
    except Exception as err:  # e.g. the model server is down
        log = {"question": case["question"], "steps": [], "answer": None, "router": None,
               "tools_shown": [], "error": f"{type(err).__name__}: {err}",
               "summary": {"model_calls": 0, "tool_calls": 0, "errors": 1, "seconds": 0.0}}
    return {"id": case["id"], "category": case["category"], "config": config,
            "expected_first": case["first"], "required": case["required"],
            "grade": grade(case, log, kit), "log": log}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def pct(values) -> str:
    """Share of True among the non-None values, as '87% (52/60)'."""
    vals = [v for v in values if v is not None]
    if not vals:
        return "n/a"
    return f"{100 * sum(vals) / len(vals):.0f}% ({sum(vals)}/{len(vals)})"


def report(results, configs, cases) -> str:
    """Markdown tables: summary per config, per tool, per category, and every mistake."""
    by_cfg = defaultdict(list)
    for r in results:
        by_cfg[r["config"]].append(r)
    lines = ["# Tool-choice evaluation", "",
             f"{len(cases)} questions x {len(configs)} setups = {len(results)} runs. "
             f"Model: {agent.MODEL}. Generated {datetime.now():%Y-%m-%d %H:%M}.", "",
             "## Summary per setup", "",
             "| Setup | First tool right | Arguments right | Task success | Router right | Unsafe calls | "
             "Empty-answer retries | Avg tools shown | Avg model calls | Avg tool errors | Median s | 90th pct s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in configs:
        rs = by_cfg[c]
        g = [r["grade"] for r in rs]
        secs = sorted(r["log"]["summary"]["seconds"] for r in rs)
        p90 = secs[min(len(secs) - 1, int(0.9 * len(secs)))] if secs else 0
        lines.append(
            f"| {c} | {pct([x['first_ok'] for x in g])} | {pct([x['arg_ok'] for x in g])} | "
            f"{pct([x['success'] for x in g])} | {pct([x['router_ok'] for x in g])} | "
            f"{sum(x['unsafe'] for x in g)} | {sum(bool(r['log'].get('answer_retry')) for r in rs)} | "
            f"{statistics.mean(len(r['log']['tools_shown']) for r in rs):.1f} | "
            f"{statistics.mean(r['log']['summary']['model_calls'] for r in rs):.1f} | "
            f"{statistics.mean(r['log']['summary']['errors'] for r in rs):.2f} | "
            f"{statistics.median(secs):.1f} | {p90:.1f} |")

    lines += ["", "## Task success per category", "",
              "| Category | " + " | ".join(configs) + " |", "|---|" + "---|" * len(configs)]
    for cat in ["single", "multi", "ambiguous", "no_tool"]:
        row = [pct([r["grade"]["success"] for r in by_cfg[c] if r["category"] == cat]) for c in configs]
        lines.append(f"| {cat} | " + " | ".join(row) + " |")

    lines += ["", "## First-tool accuracy per tool (single-tool questions, 2 each)", "",
              "| Expected tool | " + " | ".join(configs) + " |", "|---|" + "---|" * len(configs)]
    tools = sorted({r["expected_first"][0] for r in results if r["category"] == "single"})
    for t in tools:
        row = [pct([r["grade"]["first_ok"] for r in by_cfg[c]
                    if r["category"] == "single" and r["expected_first"][0] == t]) for c in configs]
        lines.append(f"| {t} | " + " | ".join(row) + " |")

    lines += ["", "## Every mistake", "", "| Setup | Case | Question | Expected first | Got first | "
              "Required missing | Router | Note |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        g = r["grade"]
        if g["success"]:
            continue
        used = {s["tool"] for s in r["log"]["steps"] if not s["error"]}
        missing = [t for t in r["required"] if t not in used]
        note = r["log"].get("error") or ("unsafe call" if g["unsafe"] else
                                         ("no answer" if not g["answered"] else ""))
        lines.append(f"| {r['config']} | {r['id']} | {r['log']['question'][:60]} | "
                     f"{', '.join(r['expected_first'])} | {', '.join(g['first_tools'])} | "
                     f"{', '.join(missing) or '-'} | {r['log'].get('router') or '-'} | {note} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Tool-choice evaluation of the local model.")
    parser.add_argument("--configs", default=",".join(CONFIGS), help="comma-separated: " + ", ".join(CONFIGS))
    parser.add_argument("--cases", help="comma-separated case ids (default: all)")
    parser.add_argument("--workers", type=int, default=4, help="runs at the same time (default 4)")
    parser.add_argument("--real-safety", action="store_true", help="run SafetySummary for real (slow)")
    parser.add_argument("--with-placeholders", action="store_true",
                        help="also offer Om's CustomTool placeholder (as in the 2026-11-20 baseline)")
    args = parser.parse_args()

    configs = args.configs.split(",")
    cases = json.loads(CASES_FILE.read_text())["cases"]
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["id"] in wanted]

    print("loading tools ... (ChemCrow's libraries take a few minutes to load)", flush=True)
    # All tools incl. mocks; CustomTool only with --with-placeholders (fix 1).
    kit = agent.load_kit("chemcrow", include_mock=True, placeholders=args.with_placeholders)
    if not args.real_safety:  # SafetySummary takes minutes per call: mock it for the eval
        import chemcrow_tools
        kit["tools"] = dict(kit["tools"], SafetySummary=lambda **kw: chemcrow_tools._mock("SafetySummary"))
    print(f"{len(kit['schemas'])} tools, {len(cases)} cases, configs {configs}", flush=True)

    jobs = [(case, cfg) for cfg in configs for case in cases]
    results, started = [], time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, res in enumerate(pool.map(lambda job: run_one(job[0], job[1], kit), jobs), 1):
            results.append(res)
            mark = "ok " if res["grade"]["success"] else "BAD"
            print(f"[{i}/{len(jobs)}] {mark} {res['config']:10} {res['id']:9} first={res['grade']['first_tools']}",
                  flush=True)

    out = OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw.json").write_text(json.dumps(results, indent=2, default=str))
    (out / "report.md").write_text(report(results, configs, cases))
    print(f"\ndone in {time.perf_counter() - started:.0f}s. Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
