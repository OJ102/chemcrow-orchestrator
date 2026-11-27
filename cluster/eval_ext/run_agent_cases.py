"""Run the standalone live eval against cluster/agent.py."""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
SETUPS = {
    "all-no-think": ("all", False),
    "auto-no-think": ("auto", False),
    "all-think": ("all", True),
    "auto-think": ("auto", True),
}
OPV_TOOLS = {"find_molecule", "most_similar", "properties", "compare"}


def normalize_name(value):
    return re.sub(r"[\s_-]+", "", str(value)).lower()


def arguments(step):
    try:
        args = json.loads(step["arguments"])
    except (TypeError, ValueError):
        return {}
    return args if isinstance(args, dict) else {}


def matches(step, rule):
    args = arguments(step)
    tool = rule["tool"]
    if step["tool"] != tool:
        return False
    for key, value in rule.get("args", {}).items():
        actual = args.get(key)
        if tool in OPV_TOOLS and key.startswith("name"):
            actual, value = normalize_name(actual), normalize_name(value)
        if actual != value:
            return False
    if "pair" in rule:
        actual = sorted(normalize_name(args.get(key)) for key in ("name_a", "name_b"))
        if actual != sorted(map(normalize_name, rule["pair"])):
            return False
    return True


def grade_trace(case, log):
    failures = []
    steps = log["steps"]
    matched_indexes = {}
    for rule in case["require"]:
        tool = rule["tool"]
        matched = [
            index for index, step in enumerate(steps)
            if matches(step, rule) and not step["error"]
            and bool(step["result"].get("mock")) == rule.get("mock", False)
        ]
        if matched:
            matched_indexes.setdefault(tool, []).extend(matched)
        elif any(matches(step, rule) for step in steps):
            failures.append(f"Call to {tool} returned an error or an unexpected mock status")
        else:
            failures.append(f"Missing expected call: {rule}")

    forbidden = sorted({step["tool"] for step in steps} & (set(case.get("forbid", [])) | {"CustomTool"}))
    if forbidden:
        failures.append(f"Unexpected tool choice: {', '.join(forbidden)}")

    if log["toolset"] == "auto":
        missing = set(case.get("auto_groups", [])) - set(log["router"] or [])
        if missing:
            failures.append(f"Missing router groups: {', '.join(sorted(missing))}")

    followup = case.get("followup")
    if followup:
        source = followup["source"]
        target = followup["target"]
        for index in matched_indexes.get(source, []):
            hits = {
                normalize_name(hit["name"])
                for hit in steps[index]["result"].get("results", [])
            }
            inspected = {
                normalize_name(arguments(step).get("name"))
                for step in steps[index + 1:]
                if step["tool"] == target and not step["error"]
            }
            if len(hits & inspected) >= followup["count"]:
                break
        else:
            failures.append(f"Expected {target} calls for {followup['count']} returned {source} hits")

    answer = log.get("answer") or ""
    if not answer.strip():
        failures.append("Empty final answer")
    else:
        for pattern in case.get("answer_all", []):
            if not re.search(pattern, answer, re.IGNORECASE):
                failures.append(f"Missing requested final-answer evidence: {pattern}")
    return failures


def validate_cases(cases, kit):
    for case in cases:
        unknown_tools = {rule["tool"] for rule in case["require"]} - kit["schemas"].keys()
        unknown_groups = set(case.get("auto_groups", [])) - kit["toolsets"].keys()
        if unknown_tools or unknown_groups:
            raise ValueError(
                f"{case['id']} references unavailable tools {sorted(unknown_tools)} "
                f"or groups {sorted(unknown_groups)}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-dir", type=Path, default=HERE.parent)
    parser.add_argument("--setup", action="append", choices=SETUPS, help="Repeat to select multiple setups")
    parser.add_argument("--case", action="append", help="Repeat to select multiple case IDs")
    parser.add_argument("--list", action="store_true", help="List case IDs without starting the agent")
    parser.add_argument("--placeholders", action="store_true", help="Expose CustomTool in the all menus")
    parser.add_argument("--out", type=Path, default=Path("agent-eval-results.jsonl"))
    args = parser.parse_args()

    cases = json.loads((HERE / "cases.json").read_text())
    ids = {case["id"] for case in cases}
    if len(ids) != len(cases):
        parser.error("Duplicate case IDs")
    if args.case:
        missing = set(args.case) - ids
        if missing:
            parser.error(f"Unknown case IDs: {', '.join(sorted(missing))}")
        cases = [case for case in cases if case["id"] in args.case]
    if args.list:
        for case in cases:
            print(case["id"])
        return 0
    if not (args.agent_dir / "agent.py").is_file():
        parser.error(f"agent.py not found in {args.agent_dir}")

    sys.path.insert(0, str(args.agent_dir.resolve()))
    import agent

    kit = agent.load_kit("chemcrow", include_mock=True, placeholders=args.placeholders)
    validate_cases(cases, kit)
    unsuccessful = 0
    with args.out.open("x", encoding="utf-8") as out:
        for setup in args.setup or SETUPS:
            toolset, think = SETUPS[setup]
            counts = dict.fromkeys(("pass", "fail", "run_error"), 0)
            for case in cases:
                record = {"case": case["id"], "setup": setup, "placeholders": args.placeholders}
                try:
                    log = agent.ask(case["q"], kit, toolset=toolset, think=think, verbose=False)
                    failures = grade_trace(case, log)
                    record.update(status="fail" if failures else "pass", failures=failures, log=log)
                except Exception as exc:
                    record.update(status="run_error", exception=f"{type(exc).__name__}: {exc}")
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                counts[record["status"]] += 1
                details = record.get("exception") or " | ".join(record.get("failures", []))
                print(f"{setup} {case['id']} {record['status']} {details}".rstrip(), flush=True)
            print(f"{setup} {counts['pass']}/{len(cases)} passed, "
                  f"{counts['fail']} failed checks, {counts['run_error']} run errors", flush=True)
            unsuccessful += counts["fail"] + counts["run_error"]
    return int(bool(unsuccessful))


if __name__ == "__main__":
    raise SystemExit(main())
