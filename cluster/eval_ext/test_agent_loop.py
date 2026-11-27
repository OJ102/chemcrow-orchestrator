"""Scripted checks for the production agent loop, with no model or chemistry services."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch


class ToolError(Exception):
    pass


def call(name, args="{}", call_id="call"):
    return {"tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": args},
    }]}


def schema(name):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}


def kit(**tools):
    return {"tools": tools, "schemas": {name: schema(name) for name in tools}, "error": ToolError}


class AgentLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("agent_under_test", cls.agent_dir / "agent.py")
        cls.agent = importlib.util.module_from_spec(spec)
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "llm").mkdir()
            (home / "llm" / ".api_key").write_text("offline-test-key")
            with patch.object(Path, "home", return_value=home):
                spec.loader.exec_module(cls.agent)

    def scripted(self, responses, tools, **opts):
        requests = []

        def chat(messages, **kwargs):
            requests.append((list(messages), kwargs))
            return next(replies)

        replies = iter(responses)
        with patch.object(self.agent, "chat", side_effect=chat):
            log = self.agent.ask("Test question", tools, verbose=False, **opts)
        return log, requests

    def test_tool_output_is_forwarded_and_bad_arguments_can_be_corrected(self):
        def properties(name):
            if name == "IT-4FF":
                raise ToolError("Closest names: ['IT-4F']")
            return {"name": name, "aromatic_rings": 4}

        log, requests = self.scripted([
            call("properties", '{"name":"IT-4FF"}', "bad"),
            call("properties", '{"name":"IT-4F"}', "good"),
            {"content": "IT-4F has four aromatic rings."},
        ], kit(properties=properties), expect=("properties",))
        self.assertEqual(requests[0][0][0], {"role": "system", "content": self.agent.SYSTEM_PROMPT})
        self.assertEqual(requests[1][0][-1]["tool_call_id"], "bad")
        self.assertIn("Closest names", json.loads(requests[1][0][-1]["content"])["error"])
        self.assertEqual(requests[2][0][-1]["tool_call_id"], "good")
        self.assertEqual(json.loads(requests[2][0][-1]["content"])["name"], "IT-4F")
        self.assertEqual([step["error"] for step in log["steps"]], [True, False])
        self.assertTrue(log["summary"]["expected_tools_used"])

    def test_reordered_duplicate_arguments_execute_once(self):
        compare = Mock(return_value={"similarity": 0.5})
        log, requests = self.scripted([
            call("compare", '{"name_a":"Y6","name_b":"ITIC"}'),
            call("compare", '{ "name_b":"ITIC", "name_a":"Y6" }'),
            {"content": "The similarity is 0.5."},
        ], kit(compare=compare))
        compare.assert_called_once_with(name_a="Y6", name_b="ITIC")
        self.assertIn("already called", log["steps"][1]["result"]["error"])
        self.assertEqual(requests[2][1]["tool_choice"], "auto")

    def test_mock_is_blocked_with_different_arguments_but_human_can_retry(self):
        search = Mock(return_value={"mock": True, "result": "[MOCK] unavailable"})
        human = Mock(return_value={"mock": True, "result": "[MOCK user reply]"})
        log, _ = self.scripted([
            call("LiteratureSearch", '{"query":"OPV packing"}'),
            call("LiteratureSearch", '{"query":"OPV charge transport"}'),
            call("Human", '{"question":"Which source?"}'),
            call("Human", '{"question":"Is Wikipedia acceptable?"}'),
            {"content": "The research tool was unavailable."},
        ], kit(LiteratureSearch=search, Human=human))
        search.assert_called_once()
        self.assertEqual(human.call_count, 2)
        self.assertEqual([step["error"] for step in log["steps"]], [False, True, False, False])
        self.assertIn("unavailable", log["steps"][1]["result"]["error"])

    def test_error_budget_disables_tools_on_next_turn(self):
        properties = Mock(side_effect=ToolError("Unknown molecule"))
        failures = [call("properties", json.dumps({"name": f"invalid{i}"}))
                    for i in range(self.agent.MAX_ERRORS)]
        _, requests = self.scripted(failures + [{"content": "No result."}], kit(properties=properties))
        self.assertEqual(properties.call_count, self.agent.MAX_ERRORS)
        self.assertEqual([options["tool_choice"] for _, options in requests],
                         ["auto"] * self.agent.MAX_ERRORS + ["none"])

    def test_last_step_and_empty_answer_retry_disable_tools(self):
        calls = [call("properties", json.dumps({"name": f"P{i}"}))
                 for i in range(self.agent.MAX_STEPS - 1)]
        log, requests = self.scripted(
            calls + [{"content": "  ", "reasoning": "Tool results reviewed"}, {"content": "Done."}],
            kit(properties=lambda name: {"name": name}), think=True,
        )
        self.assertTrue(log["answer_retry"])
        self.assertEqual(log["answer"], "Done.")
        self.assertEqual(log["summary"]["model_calls"], self.agent.MAX_STEPS + 1)
        self.assertEqual(requests[-2][1]["tool_choice"], "none")
        self.assertTrue(requests[-2][1]["think"])
        self.assertEqual(requests[-1][1]["tool_choice"], "none")
        self.assertFalse(requests[-1][1]["think"])
        self.assertEqual(requests[-1][0][-1]["content"], self.agent.FINAL_NUDGE)

    def test_auto_router_filters_and_deduplicates_then_adds_forced_group(self):
        tools = kit(properties=Mock(), PatentCheck=Mock(), Human=Mock())
        tools["toolsets"] = {
            "opv": {"description": "Team catalog", "tools": ["properties"]},
            "patents_prices": {"description": "Patent searches", "tools": ["PatentCheck", "Human"]},
        }
        tools["force_groups"] = Mock(return_value=["opv"])
        tools["always"] = ["Human"]
        log, requests = self.scripted([
            call("choose_toolsets", '{"toolsets":["patents_prices","bogus","patents_prices"]}'),
            {"content": "Done."},
        ], tools, toolset="auto", think=True)
        route_messages, route_opts = requests[0]
        self.assertEqual(route_opts["tool_choice"]["function"]["name"], "choose_toolsets")
        self.assertNotIn("think", route_opts)
        self.assertIn("Patent searches", route_messages[0]["content"])
        self.assertEqual(log["router"], ["patents_prices", "opv"])
        self.assertEqual(log["tools_shown"], ["PatentCheck", "Human", "properties"])
        self.assertEqual(log["summary"]["model_calls"], 2)
        tools["force_groups"].assert_called_once_with("Test question")

    def test_chat_request_uses_served_model_and_mode_settings(self):
        for think in (False, True):
            with self.subTest(think=think):
                reply = {"choices": [{"message": {"content": "Done."}}]}
                with patch.object(self.agent.urllib.request, "urlopen",
                                  return_value=io.BytesIO(json.dumps(reply).encode())) as send:
                    actual = self.agent.chat([], tools=[schema("properties")],
                                             tool_choice="none", think=think)
                self.assertEqual(actual, {"content": "Done."})
                request = send.call_args.args[0]
                body = json.loads(request.data)
                self.assertEqual(request.full_url, "http://127.0.0.1:8200/v1/chat/completions")
                self.assertEqual(body["model"], "qwen3.8-27b")
                self.assertEqual(body["tool_choice"], "none")
                self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": think})
                self.assertEqual(body["temperature"], 1.0 if think else 0.7)
                self.assertEqual(body["top_p"], 0.95 if think else 0.8)
                self.assertEqual(body["presence_penalty"], 0.0 if think else 1.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args, unittest_args = parser.parse_known_args()
    AgentLoopTests.agent_dir = args.agent_dir
    unittest.main(argv=[__file__, *unittest_args])
