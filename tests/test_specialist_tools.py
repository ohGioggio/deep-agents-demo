"""Specialist-only tools: Feature.only_for gives tools and prompt to named agents alone."""
import unittest

from deep_agents_demo.core import assembly
from deep_agents_demo.core.assembly import _assemble, system_prompt
from deep_agents_demo.core.feature import Feature
from deep_agents_demo.core.middleware import ToolAccess
from deep_agents_demo.core.tools import tool_name
from deep_agents_demo.models.agents import AgentDefinition


def special_tool():
    """A tool only the editor gets."""
    return "ok"


def main_tool():
    """A tool everybody gets."""
    return "ok"


NAME = tool_name(special_tool)


def build(*, editor_tools=None, read_only=False, disallowed=(), disabled=(), only_for=("editor",), approvals=()):
    feature = Feature("docs", prompt="DOCS", tools=(special_tool,), only_for=only_for, approvals=approvals)
    agents = [AgentDefinition("editor", "edits", "You edit.", tools=editor_tools, read_only=read_only,
                              disallowed=disallowed, source="built-in"),
              AgentDefinition("other", "others", "You other.")]
    return _assemble(None, [Feature("base", tools=(main_tool,)), feature], skills_prefix="",
                     disabled_tools=disabled, agents=agents, model_for=None, max_calls=5)


def spec(a, name):
    return next(s for s in a.subagents if s["name"] == name)


def denied(s):
    return next(m for m in s["middleware"] if isinstance(m, ToolAccess)).denied


def names(tools):
    return {tool_name(t) for t in tools}


class SpecialistToolTests(unittest.TestCase):
    def setUp(self):
        assembly._warned.clear()

    def test_main_agent_does_not_get_only_for_tool(self):
        a = build()
        self.assertNotIn(NAME, names(a.tools))
        self.assertNotIn("DOCS", system_prompt(a.features))

    def test_named_agent_gets_tool_even_with_tool_list(self):
        a = build(editor_tools=("main_tool",))
        s = spec(a, "editor")
        self.assertEqual(names(s["tools"]), {"main_tool", NAME})
        self.assertIn("DOCS", s["system_prompt"])
        self.assertNotIn(NAME, denied(s))

    def test_named_agent_without_list_gets_tool(self):
        a = build()
        self.assertEqual(names(spec(a, "editor")["tools"]), {"main_tool", NAME})
        self.assertEqual(a.specialist, {"editor": [special_tool]})

    def test_other_subagents_denied(self):
        a = build()
        self.assertIn(NAME, denied(spec(a, "general-purpose")))
        self.assertIn(NAME, denied(spec(a, "other")))

    def test_read_only_wins(self):
        s = spec(build(read_only=True), "editor")
        self.assertNotIn(NAME, names(s["tools"]))
        self.assertNotIn("DOCS", s["system_prompt"])

    def test_own_disallowed_wins(self):
        for tools in (None, ("main_tool",)):
            s = spec(build(disallowed=(NAME,), editor_tools=tools), "editor")
            self.assertNotIn(NAME, names(s.get("tools", ())))
            self.assertIn(NAME, denied(s))
            self.assertNotIn("DOCS", s["system_prompt"])

    def test_prompt_is_separated(self):
        self.assertEqual(spec(build(), "editor")["system_prompt"], "You edit.\n\nDOCS")

    def test_researcher_denies_specialist_tool(self):
        feature = Feature("look", tools=(main_tool,), lookups=(main_tool,))
        a = _assemble(None, [feature, Feature("docs", tools=(special_tool,), only_for=("editor",))],
                      skills_prefix="", disabled_tools=(), model_for=None, max_calls=5,
                      agents=[AgentDefinition("editor", "e", "p", source="built-in")])
        self.assertIn(NAME, denied(spec(a, "researcher")))

    def test_disabled_only_for_tool_reaches_nobody(self):
        a = build(disabled=(NAME,))
        self.assertTrue(all(NAME not in names(s.get("tools", ())) for s in a.subagents))
        self.assertNotIn("DOCS", spec(a, "editor")["system_prompt"])

    def test_unknown_agent_name_warns_once(self):
        with self.assertLogs("deep_agents_demo.core.assembly", level="WARNING") as logs:
            build(only_for=("nobody",))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("nobody", logs.output[0])

    def test_unknown_agent_name_warns_once_across_builds(self):
        with self.assertLogs("deep_agents_demo.core.assembly", level="WARNING") as logs:
            build(only_for=("nobody",))
            build(only_for=("nobody",))
            assembly.log.warning("end")  # assertLogs needs one record even if none repeat
        self.assertEqual(len([r for r in logs.output if "nobody" in r]), 1)

    def test_only_built_in_agents_get_specialist_tools(self):
        """A user or marketplace agent named like a specialist gets neither its tools nor its prompt."""
        for source in ("agents/editor.md", "marketplace:acme", ""):
            with self.subTest(source=source):
                assembly._warned.clear()
                feature = Feature("docs", prompt="DOCS", tools=(special_tool,), only_for=("editor",))
                with self.assertLogs("deep_agents_demo.core.assembly", level="WARNING") as logs:
                    a = _assemble(None, [Feature("base", tools=(main_tool,)), feature], skills_prefix="",
                                  disabled_tools=(), model_for=None, max_calls=5,
                                  agents=[AgentDefinition("editor", "e", "You edit.", source=source)])
                s = spec(a, "editor")
                self.assertNotIn(NAME, names(s.get("tools", ())))
                self.assertIn(NAME, denied(s))
                self.assertNotIn("DOCS", s["system_prompt"])
                self.assertIn("not built in", logs.output[0])

    def test_prompt_only_feature_reaches_the_named_agent(self):
        guide = Feature("guide", prompt="GUIDE", only_for=("editor",))
        a = _assemble(None, [Feature("base", tools=(main_tool,)), guide], skills_prefix="",
                      disabled_tools=(), model_for=None, max_calls=5,
                      agents=[AgentDefinition("editor", "e", "You edit.", source="built-in")])
        self.assertEqual(spec(a, "editor")["system_prompt"], "You edit.\n\nGUIDE")
        self.assertNotIn("GUIDE", system_prompt(a.features))

    def test_several_specialist_prompts_are_separated(self):
        docs = Feature("docs", prompt="DOCS", tools=(special_tool,), only_for=("editor",))
        guide = Feature("guide", prompt="GUIDE", only_for=("editor",))
        a = _assemble(None, [docs, guide], skills_prefix="", disabled_tools=(), model_for=None,
                      max_calls=5, agents=[AgentDefinition("editor", "e", "You edit.", source="built-in")])
        self.assertEqual(spec(a, "editor")["system_prompt"], "You edit.\n\nDOCS\n\nGUIDE")

    def test_approval_still_applies(self):
        a = build(approvals=(NAME,))
        self.assertIn(NAME, a.interrupt_on)

    def test_specialist_keeps_the_skill_gate_with_or_without_a_tool_list(self):
        for editor_tools in (None, ("main_tool",)):
            with self.subTest(editor_tools=editor_tools):
                feature = Feature("docs", tools=(special_tool,), only_for=("editor",), skill_only=(NAME,))
                a = _assemble(None, [Feature("base", tools=(main_tool,)), feature], skills_prefix="",
                              disabled_tools=(), model_for=None, max_calls=5,
                              agents=[AgentDefinition("editor", "edits", "You edit.", tools=editor_tools,
                                                    source="built-in")])
                access = next(m for m in spec(a, "editor")["middleware"] if isinstance(m, ToolAccess))
                self.assertIn(NAME, access.skill_only)

    def test_a_listed_skill_only_tool_is_still_visible_from_the_start(self):
        feature = Feature("base", tools=(main_tool,), skill_only=("main_tool",))
        a = _assemble(None, [feature], skills_prefix="", disabled_tools=(), model_for=None, max_calls=5,
                      agents=[AgentDefinition("editor", "edits", "You edit.", tools=("main_tool",))])
        access = next(m for m in spec(a, "editor")["middleware"] if isinstance(m, ToolAccess))
        self.assertNotIn("main_tool", access.skill_only)

    def test_only_for_feature_with_middleware_is_refused(self):
        from langchain.agents.middleware import TodoListMiddleware
        feature = Feature("docs", tools=(special_tool,), only_for=("editor",), middleware=(TodoListMiddleware(),))
        with self.assertRaisesRegex(ValueError, "only_for features can't carry middleware yet"):
            _assemble(None, [feature], skills_prefix="", disabled_tools=(), model_for=None, max_calls=5,
                      agents=[AgentDefinition("editor", "e", "p")])


if __name__ == "__main__":
    unittest.main()
