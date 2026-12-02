"""Choose which component fills each of the five slots: stand-in (stub) or real.

WHY THIS FILE EXISTS
--------------------
The orchestrator calls five components through fixed contracts (interfaces.py):
retriever (Kyle), generator (Jaxon), predictor (Arleen), gate (Arleen), ranker (Nyla).
Until a teammate's real component exists, a STAND-IN fills its slot (stubs.py, gate.py).

Before this file, switching to a real component meant editing __main__.py. Now a small
JSON settings file says which class to use for each slot, and any slot it doesn't mention
keeps its stand-in. No settings file = all stand-ins (exactly the old behaviour).

THE SETTINGS FILE (example: components.example.json in the repo root)
---------------------------------------------------------------------
    {
      "_note": "keys starting with _ are ignored, so you can leave notes",
      "generator": {
        "class": "jaxon_matgpt.adapter:MatGPTGenerator",
        "options": {"checkpoint": "/home2/someone/matgpt/step500.pt"}
      },
      "predictor": "arleen_models.adapter:OPVPredictor"
    }

  "class" is "python.module.path:ClassName": the module must be importable (installed in
  the same venv, or on PYTHONPATH). "options" (optional) are passed to the class as
  keyword arguments: ClassName(checkpoint="..."). The short form "slot": "module:Class"
  means the same as {"class": "module:Class"} with no options.

HOW IT'S USED
-------------
    python -m orchestrator --components components.json            # the demo run
    python -m orchestrator worker --db runs --components components.json

Each component is checked when it's loaded (does it have the method its contract needs?),
so a typo shows up immediately with a clear message, not halfway through a run.
"""

# importlib: Python's standard way to import a module whose name is only known at run time
# (here: read from the settings file).
import importlib
import json
from pathlib import Path
from typing import Optional, Union

from .interfaces import Tools

# The stand-in for every slot, written the same way as in the settings file.
DEFAULTS = {
    "retriever": "orchestrator.stubs:StubRetriever",
    "generator": "orchestrator.stubs:StubGenerator",
    "predictor": "orchestrator.stubs:StubPredictor",
    "gate": "orchestrator.gate:PlaceholderGate",
    "ranker": "orchestrator.gate:PlaceholderRanker",
}

# The method each slot's contract requires (interfaces.py). Checked when loading.
REQUIRED_METHOD = {
    "retriever": "retrieve",
    "generator": "generate_validate",
    "predictor": "predict",
    "gate": "decide",
    "ranker": "rank",
}


class ComponentError(Exception):
    """The settings file is wrong, or a component can't be loaded. The message says how to fix it."""


def _load_one(slot: str, spec: str, options: dict):
    """Import "module:Class", create it with options, and check it has the contract's method."""
    if ":" not in spec:
        raise ComponentError(f'{slot}: "{spec}" should look like "python.module:ClassName"')
    module_name, class_name = spec.split(":", 1)  # split at the first ":" only
    try:
        module = importlib.import_module(module_name)
    except ImportError as err:
        raise ComponentError(f"{slot}: cannot import module '{module_name}' ({err}). Is it installed "
                             f"in this venv, or on PYTHONPATH?") from err
    cls = getattr(module, class_name, None)  # None if the module has no such name
    if cls is None:
        raise ComponentError(f"{slot}: module '{module_name}' has no '{class_name}'")
    try:
        component = cls(**options)  # ** passes the dict as keyword arguments
    except Exception as err:  # wrong option names, a missing checkpoint file, ...
        raise ComponentError(f"{slot}: creating {class_name}(**{options}) failed: "
                             f"{type(err).__name__}: {err}") from err
    method = REQUIRED_METHOD[slot]
    if not callable(getattr(component, method, None)):
        raise ComponentError(f"{slot}: {class_name} has no {method}() method, which the "
                             f"{slot} contract requires (see orchestrator/interfaces.py)")
    return component


def _read_settings(path: Union[str, Path]) -> dict:
    """Read the JSON settings file into {slot: (spec, options)}, rejecting unknown slots."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError as err:
        raise ComponentError(f"components file not found: {path}") from err
    except json.JSONDecodeError as err:
        raise ComponentError(f"{path} is not valid JSON: {err}") from err
    if not isinstance(raw, dict):
        raise ComponentError(f"{path} must contain a JSON object: {{\"generator\": ..., ...}}")

    settings = {}
    for slot, value in raw.items():
        if slot.startswith("_"):  # a note, e.g. "_note": "..."
            continue
        if slot not in DEFAULTS:  # most likely a typo, e.g. "generater"
            raise ComponentError(f"unknown slot '{slot}' in {path}; the slots are: {', '.join(DEFAULTS)}")
        if isinstance(value, str):  # short form: "slot": "module:Class"
            settings[slot] = (value, {})
        elif isinstance(value, dict) and isinstance(value.get("class"), str):
            options = value.get("options", {})
            if not isinstance(options, dict):
                raise ComponentError(f'{slot}: "options" must be a JSON object')
            settings[slot] = (value["class"], options)
        else:
            raise ComponentError(f'{slot}: expected "module:Class" or {{"class": "module:Class", "options": {{...}}}}')
    return settings


def load_tools(path: Optional[Union[str, Path]] = None) -> tuple[Tools, dict[str, str]]:
    """Build the five components.

    Input:  path - the JSON settings file, or None for all stand-ins.
    Output: (Tools, {slot: "module:Class" actually used}), so a program can print and log
            which components a run used.
    """
    settings = _read_settings(path) if path else {}
    chosen, used = {}, {}
    for slot, default in DEFAULTS.items():
        spec, options = settings.get(slot, (default, {}))
        chosen[slot] = _load_one(slot, spec, options)
        used[slot] = spec
    return Tools(**chosen), used


def describe(used: dict[str, str]) -> str:
    """One line per slot saying which class fills it and whether it's a stand-in."""
    # {spec:<40} pads the name to 40 characters so the labels line up in a column.
    return "\n".join(f"  {slot:<9} {spec:<40}" + (" (stand-in)" if spec == DEFAULTS[slot] else " (REAL)")
                     for slot, spec in used.items())


def all_stand_ins(used: dict[str, str]) -> bool:
    """True if every slot still has its stand-in (so every result is fake)."""
    return all(spec == DEFAULTS[slot] for slot, spec in used.items())
