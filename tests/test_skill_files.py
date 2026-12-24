"""Skill file names every system can hold, and a skill folder that a failed write can't destroy."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from deep_agents_demo.features.skills.format import render_skill_md, validate
from deep_agents_demo.features.skills.manager import SkillManager
from deep_agents_demo.persistence.versioned_store import VersionedStore
from deep_agents_demo.startup.runtime import skill_manager

BAD_FILES = (
    {"steps?.md": "x"},
    {"notes": "x", "notes/a.md": "y"},
    {"Notes": "x", "notes/a.md": "y"},
    {"a/when: b.md": "x"},
    {"references/when: urgent.md": "x"},
    {"nul": "x"},
    {"docs/COM1.txt": "x"},
    {"a/b.": "x"},
    {"A.md": "x", "a.md": "y"},
    {"skill.md": "x"},
    {"a": "x", "./a": "y"},
    {".": "x"},
)
GOOD_FILES = {"references/a.md": "x", "scripts/run.py": "y", "notes.v2/b.md": "z", "null.md": "n",
              "console/c.md": "c", "with space.md": "s", "accenti-è.md": "e"}


def skill(name, files):
    return {"SKILL.md": render_skill_md(name, "d", "i"), **files}


class SkillFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = VersionedStore(self.root / "skills.sqlite")
        self.addCleanup(self.store.close)
        self.said = []
        self.manager = SkillManager(self.store, "alice", self.root, say=self.said.append)
        self.folder = self.root / "user-skills" / "alice"
        self.tools = {t.__name__: t for t in self.manager.tools()}

    def create(self, name="greeting-style", files=None):
        return json.loads(self.tools["create_skill"](name, "d", "i", files))

    def test_unwritable_names_are_refused(self):
        for files in BAD_FILES:
            with self.subTest(files=files):
                self.assertTrue(validate("bad-one", skill("bad-one", files)))
                self.assertFalse(self.create("bad-one", files)["saved"])
        self.assertIsNone(self.store.get("user", "alice", "bad-one"))
        self.assertTrue(validate("con", skill("con", {})))

    def test_ordinary_names_still_save(self):
        result = self.create("good-one", GOOD_FILES)
        self.assertTrue(result["saved"], result)
        for path, text in GOOD_FILES.items():
            self.assertEqual((self.folder / "good-one" / path).read_text(encoding="utf-8"), text)
        self.assertNotIn("Warning", result["note"])
        self.assertEqual(self.said, [])
        self.assertEqual(sorted(p.name for p in self.folder.parent.iterdir()), ["alice"])

    def test_update_delete_and_remove_reach_the_disk(self):
        self.create("good-one", {"a.md": "1", "b/c.md": "2"})
        self.create("second-one")
        self.tools["update_skill"]("good-one", files={"a.md": "new"}, delete_files=["b/c.md"])
        self.assertEqual((self.folder / "good-one" / "a.md").read_text(), "new")
        self.assertFalse((self.folder / "good-one" / "b" / "c.md").exists())
        (self.folder / "stray.txt").write_text("x")
        self.tools["remove_skill"]("second-one")
        self.assertEqual([p.name for p in self.folder.iterdir()], ["good-one"])

    def test_a_bad_skill_already_stored_is_skipped_with_a_warning(self):
        self.create()
        for name, files in (("bad-one", {"n": "x", "n/a": "y"}), ("bad-two", {"x:y": "z"}),
                            ("bad-three", {"../../escape.md": "z"}), ("bad-four", {"q" * 300: "z"})):
            self.store.save("user", "alice", name, skill(name, files), "create")
        fresh = SkillManager(self.store, "alice", self.root, say=self.said.append)
        fresh.sync_folder()
        self.assertEqual([p.name for p in self.folder.iterdir()], ["greeting-style"])
        self.assertFalse((self.root / "escape.md").exists())
        text = " ".join(self.said)
        for name in ("bad-one", "bad-two", "bad-three", "bad-four"):
            self.assertIn(name, text)
        count = len(self.said)
        fresh.sync_folder()
        self.assertEqual(len(self.said), count)  # not repeated

    def test_start_up_passes_the_warning_to_the_ui(self):
        self.store.save("user", "alice", "bad-one", skill("bad-one", {"a?": "x"}), "create")
        resources = SimpleNamespace(skill_store=self.store, settings=SimpleNamespace(
            paths=SimpleNamespace(workspace=self.root)))
        skill_manager(resources, "alice", self.said.append)
        self.assertIn("bad-one", " ".join(self.said))

    @unittest.skipUnless(os.name == "nt", "only Windows refuses to rename a folder with an open file")
    def test_a_file_held_open_survives_and_the_next_sync_repairs_it(self):
        self.create("good-one", {"a.md": "old"})
        with open(self.folder / "good-one" / "SKILL.md", encoding="utf-8"):
            other = self.create("second-one")
            self.assertTrue(other["saved"])
            self.assertNotIn("Warning", other["note"])  # the open skill did not change
            self.assertTrue((self.folder / "second-one" / "SKILL.md").is_file())
            changed = json.loads(self.tools["update_skill"]("good-one", files={"a.md": "new"}))
            self.assertTrue(changed["saved"])
            self.assertIn("Warning", changed["note"])
            self.assertEqual((self.folder / "good-one" / "a.md").read_text(), "old")
            removed = json.loads(self.tools["remove_skill"]("good-one"))
            self.assertTrue(removed["saved"])
            self.assertTrue((self.folder / "good-one" / "SKILL.md").is_file())
        self.manager.sync_folder()
        self.assertEqual([p.name for p in self.folder.iterdir()], ["second-one"])
        self.assertEqual(sorted(p.name for p in self.folder.parent.iterdir()), ["alice"])


if __name__ == "__main__":
    unittest.main()
