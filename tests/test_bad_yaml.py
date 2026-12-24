"""Invalid YAML frontmatter is a normal refusal everywhere, never an exception."""
import json
import tempfile
import unittest
from pathlib import Path

from deep_agents_demo.core.items import split_frontmatter
from deep_agents_demo.features.agents.manager import AgentManager
from deep_agents_demo.features.skills.format import render_skill_md
from deep_agents_demo.features.skills.manager import SkillManager
from deep_agents_demo.persistence.versioned_store import VersionedStore

BAD = "---\nname: my-skill\ndescription: Use when: the user asks\n---\nbody\n"
BAD_DATE = "---\nname: my-skill\ndescription: 2026-13-45\n---\nbody\n"  # safe_load raises ValueError
# safe_load raises RecursionError
DEEP = "---\nname: my-skill\ndescription: d\nx: " + "[" * 1500 + "\n---\nbody\n"


class BadYaml(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = VersionedStore(self.root / "items.sqlite")
        self.addCleanup(self.store.close)
        self.skills = SkillManager(self.store, "alice", self.root)
        self.agents = AgentManager(self.store, "alice", frozenset({"ls"}))
        self.skill_tools = {t.__name__: t for t in self.skills.tools()}

    def test_split_frontmatter_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "YAML"):
            split_frontmatter(BAD)

    def test_good_and_missing_frontmatter_are_unchanged(self):
        front, body = split_frontmatter("---\nname: a\ndescription: 'x: y'\n---\nbody\n")
        self.assertEqual((front, body), ({"name": "a", "description": "x: y"}, "body\n"))
        self.assertEqual(split_frontmatter("no frontmatter"), ({}, "no frontmatter"))

    def assert_refused(self, change):
        self.assertTrue(change.errors)
        self.assertIn("YAML", " ".join(change.errors))
        request = change.as_request()  # the approval preview can still be built
        self.assertIn("YAML", request.summary)

    def test_import_preview_and_tool(self):
        folder = self.root / "bad"
        folder.mkdir()
        for text in (BAD, BAD_DATE):
            with self.subTest(text=text):
                (folder / "SKILL.md").write_text(text)
                change = self.skills.plan("import_skill", {"path": str(folder)})
                self.assertTrue(change.errors)
                result = json.loads(self.skill_tools["import_skill"](str(folder)))
                self.assertFalse(result["saved"])
        (folder / "SKILL.md").write_text(BAD)
        self.assert_refused(self.skills.plan("import_skill", {"path": str(folder)}))

    def make_good(self):
        self.assertTrue(self.skills.apply(self.skills.plan_create("good-one", "d", "i"))["saved"])

    def test_update_and_create_with_bad_skill_md(self):
        self.make_good()
        self.skills.known_tools = frozenset({"ls"})  # warnings read the declared tools
        args = {"name": "good-one", "files": {"SKILL.md": BAD}}
        self.assert_refused(self.skills.plan("update_skill", args))
        self.assertFalse(json.loads(self.skill_tools["update_skill"](**args))["saved"])
        created = self.skills.plan("create_skill", {"name": "new-one", "description": "d",
                                                    "instructions": "i"})
        self.assertEqual(created.errors, [])

    def test_a_stored_bad_skill_is_refused_on_update_and_listed(self):
        """A row saved by an older version: reading it never raises."""
        self.store.save("user", "alice", "my-skill", {"SKILL.md": BAD}, "create")
        self.store.save("marketplace", "", "my-skill", {"SKILL.md": BAD}, "publish")
        args = {"name": "my-skill", "description": "new"}
        self.assert_refused(self.skills.plan("update_skill", args))
        self.assertFalse(json.loads(self.skill_tools["update_skill"](**args))["saved"])
        self.assertEqual(self.skills.browse()[0]["description"], "")
        for name, args in (("remove_skill", {"name": "my-skill"}), ("publish_skill", {"name": "my-skill"}),
                           ("install_skill", {"name": "my-skill"})):
            with self.subTest(name=name):
                self.assertTrue(self.skills.plan(name, args).summary())
        self.skills.sync_folder()

    def test_agent_files_end_in_a_refusal(self):
        for text in (BAD, BAD_DATE):
            with self.subTest(text=text):
                path = self.root / "a.md"
                path.write_text(text.replace("my-skill", "critic"))
                change = self.agents.plan("import_agent", {"path": str(path)})
                self.assertIn("YAML", " ".join(change.errors))
                tools = {t.__name__: t for t in self.agents.tools()}
                self.assertFalse(json.loads(tools["import_agent"](str(path)))["saved"])

    def test_deeply_nested_frontmatter_is_refused_too(self):
        folder = self.root / "deep"
        folder.mkdir()
        (folder / "SKILL.md").write_text(DEEP)
        self.assert_refused(self.skills.plan("import_skill", {"path": str(folder)}))
        self.assertFalse(json.loads(self.skill_tools["import_skill"](str(folder)))["saved"])
        path = self.root / "a.md"
        path.write_text(DEEP.replace("my-skill", "critic"))
        self.assertIn("YAML", " ".join(self.agents.plan("import_agent", {"path": str(path)}).errors))
        tools = {t.__name__: t for t in self.agents.tools()}
        self.assertFalse(json.loads(tools["import_agent"](str(path)))["saved"])

    def test_a_stored_deeply_nested_item_is_read_without_raising(self):
        self.store.save("user", "alice", "my-skill", {"SKILL.md": DEEP}, "create")
        self.store.save("marketplace", "", "my-skill", {"SKILL.md": DEEP}, "publish")
        args = {"name": "my-skill", "description": "new"}
        self.assert_refused(self.skills.plan("update_skill", args))
        self.assertFalse(json.loads(self.skill_tools["update_skill"](**args))["saved"])
        self.assertEqual(self.skills.browse()[0]["description"], "")
        self.assertTrue(self.skills.plan("publish_skill", {"name": "my-skill"}).summary())
        self.skills.sync_folder()  # Deep Agents would crash loading it: it is not written
        self.assertFalse((self.root / "user-skills" / "alice" / "my-skill").exists())
        self.assertIn("my-skill", " ".join(self.skills.sync_problems))
        text = DEEP.replace("my-skill", "critic")
        store = VersionedStore(self.root / "agents.sqlite")
        self.addCleanup(store.close)
        store.save("user", "alice", "critic", {"agent.md": text}, "create")
        agents = AgentManager(store, "alice", frozenset({"ls"}))
        self.assertEqual(agents.definitions()[1], [])
        self.assertIn("YAML", agents.definitions()[2][0])
        self.assertTrue(agents.plan("remove_agent", {"name": "critic"}).summary())

    def test_nesting_that_loads_but_could_not_be_written_back_is_refused(self):
        nested = "[" * 400 + "]" * 400
        text = f"---\nname: my-skill\ndescription: d\nx: {nested}\n---\nbody\n"
        loop = "---\nname: my-skill\ndescription: d\nx: &a [*a]\n---\nbody\n"  # contains itself
        for bad in (text, loop):
            with self.assertRaisesRegex(ValueError, "YAML"):
                split_frontmatter(bad)
        fine = "---\nx: " + "[" * 20 + "]" * 20 + "\ny: &b [1]\nz: [*b, *b]\n---\n"
        self.assertEqual(split_frontmatter(fine)[0]["z"], [[1], [1]])

    def test_nested_pairs_count_towards_the_depth(self):
        """``!!pairs`` loads as a list of tuples."""
        def pairs(depth):
            return "x: " + "!!pairs [a: " * depth + "1" + "]" * depth
        text = f"---\nname: my-skill\ndescription: d\n{pairs(60)}\n---\nbody\n"
        folder = self.root / "pairs"
        folder.mkdir()
        (folder / "SKILL.md").write_text(text)
        self.assert_refused(self.skills.plan("import_skill", {"path": str(folder)}))
        path = self.root / "a.md"
        path.write_text(text.replace("my-skill", "critic"))
        self.assertIn("YAML", " ".join(self.agents.plan("import_agent", {"path": str(path)}).errors))
        self.assertEqual(split_frontmatter(f"---\n{pairs(3)}\n---\n")[0]["x"][0][0], "a")

    def test_skill_md_rendering_still_round_trips(self):
        files = {"SKILL.md": render_skill_md("my-skill", "Use when: asked", "body")}
        self.assertEqual(split_frontmatter(files["SKILL.md"])[0]["description"], "Use when: asked")


if __name__ == "__main__":
    unittest.main()
