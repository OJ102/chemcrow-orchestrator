"""Tests for components.py: choosing stand-in or real components from a JSON file.

The "real" components here are tiny test classes defined in this file. They're loaded
by name ("orchestrator.tests.test_components:EchoGenerator"), exactly the way a
teammate's class would be.
"""

import json

import pytest

from orchestrator import GenerationResult, RunConfig, build_graph
from orchestrator.components import DEFAULTS, ComponentError, all_stand_ins, load_tools
from orchestrator.policies import PLACEHOLDER_POLICY
from orchestrator.stubs import StubGenerator

from .fakes import CONSTRAINTS, PARTNER

THIS = "orchestrator.tests.test_components"  # this module's import path


class EchoGenerator:
    """A pretend 'real' generator: remembers its options and invents nothing."""

    def __init__(self, checkpoint="none", temperature=1.0):
        self.checkpoint = checkpoint  # stored so the test can check options arrived
        self.temperature = temperature

    def generate_validate(self, packet):
        return GenerationResult(valid=[], rejected=[])


class NoMethod:
    """Has no generate_validate(), so it doesn't satisfy the generator contract."""


def write(tmp_path, settings) -> str:
    """Save settings as a JSON file in pytest's temporary folder; return its path."""
    path = tmp_path / "components.json"
    path.write_text(json.dumps(settings))
    return str(path)


def test_no_file_means_all_stand_ins():
    tools, used = load_tools(None)
    assert used == DEFAULTS
    assert all_stand_ins(used)
    assert isinstance(tools.generator, StubGenerator)


def test_named_class_with_options_fills_only_its_slot(tmp_path):
    path = write(tmp_path, {"_note": "ignored", "generator": {
        "class": f"{THIS}:EchoGenerator", "options": {"checkpoint": "/models/x.pt", "temperature": 0.5}}})
    tools, used = load_tools(path)
    assert isinstance(tools.generator, EchoGenerator)
    assert (tools.generator.checkpoint, tools.generator.temperature) == ("/models/x.pt", 0.5)
    assert used["generator"] == f"{THIS}:EchoGenerator"
    assert used["predictor"] == DEFAULTS["predictor"]  # untouched slots keep their stand-in
    assert not all_stand_ins(used)


def test_short_form_string(tmp_path):
    tools, _ = load_tools(write(tmp_path, {"generator": f"{THIS}:EchoGenerator"}))
    assert tools.generator.checkpoint == "none"  # no options -> the class's defaults


@pytest.mark.parametrize("settings, message", [
    ({"generater": f"{THIS}:EchoGenerator"}, "unknown slot 'generater'"),  # typo in the slot name
    ({"generator": "no_such_package.mod:Thing"}, "cannot import module"),
    ({"generator": f"{THIS}:Missing"}, "has no 'Missing'"),
    ({"generator": f"{THIS}:NoMethod"}, "has no generate_validate() method"),
    ({"generator": f"{THIS}EchoGenerator"}, "should look like"),  # forgot the ":"
    ({"generator": {"class": f"{THIS}:EchoGenerator", "options": {"wrong_name": 1}}}, "failed"),
    ({"generator": {"options": {}}}, "expected"),  # no "class"
])
def test_bad_settings_give_clear_errors(tmp_path, settings, message):
    with pytest.raises(ComponentError, match=message.replace("(", r"\(").replace(")", r"\)")):
        load_tools(write(tmp_path, settings))


def test_missing_or_broken_file(tmp_path):
    with pytest.raises(ComponentError, match="not found"):
        load_tools(tmp_path / "nope.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{ not json")
    with pytest.raises(ComponentError, match="not valid JSON"):
        load_tools(broken)


def test_loaded_components_run_the_graph(tmp_path):
    """The loaded Tools plug straight into build_graph. A generator that invents nothing
    makes the run end without a shortlist, and nothing crashes."""
    tools, _ = load_tools(write(tmp_path, {"generator": f"{THIS}:EchoGenerator"}))
    graph = build_graph(tools)
    config = RunConfig(target_type="donor", fixed_partner_smiles=PARTNER, constraints=CONSTRAINTS,
                       candidate_limit=4, seed=1)
    result = graph.invoke({"run_id": "r1", "objective": "test", "config": config, "policy": PLACEHOLDER_POLICY},
                          {"configurable": {"thread_id": "r1"}})
    assert result["ranked"] == []
