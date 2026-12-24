"""The approval shows every change, and no one-line field can add lines to it."""
import difflib
import json
import tempfile
import unittest
from pathlib import Path

from deep_agents_demo.core.approvals import generic_request
from deep_agents_demo.features.agents.manager import AGENT_FILE, AgentChange, AgentManager
from deep_agents_demo.features.skills.manager import SkillChange, SkillManager
from deep_agents_demo.persistence.versioned_store import AGENT_TABLES, VersionedStore

# Everything str.splitlines() splits on, besides "\n".
BREAKS = ["\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
HIDDEN = "changed, but not visible in a diff; see the full text"


def old_diff(before, after):
    """The diff as it was made before, to hold ordinary text to it byte for byte."""
    lines = []
    for path in sorted(set(before) | set(after)):
        old, new = before.get(path, ""), after.get(path, "")
        if old != new:
            lines += difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="",
                                          fromfile=f"a/{path}" if path in before else "/dev/null",
                                          tofile=f"b/{path}" if path in after else "/dev/null")
    return "\n".join(lines) or "(no changes)"


class Diffs(unittest.TestCase):
    def requests(self, old, new):
        """The request for changing one file from ``old`` to ``new``, as a skill and as an agent."""
        for change_type, path in ((SkillChange, "SKILL.md"), (AgentChange, AGENT_FILE)):
            yield change_type("update", "demo", "alice", before={path: old}, after={path: new},
                              version_from=1, version_to=2).as_request()

    def assert_shown(self, request, *parts):
        changes = next(line for line in request.summary.split("\n") if line.startswith("  Changes:"))
        self.assertNotEqual(request.diff, "(no changes)")
        self.assertFalse("+0 lines, -0 lines · files" in changes, changes)
        for part in parts:
            self.assertIn(part, request.diff)

    def test_another_line_break_instead_of_a_newline_is_a_change(self):
        plain = "x = 1  #\nimport os\n"
        for char in BREAKS:
            joined = f"x = 1  #{char}import os\n"
            for old, new in ((plain, joined), (joined, plain)):
                with self.subTest(char=ascii(char), old=ascii(old)):
                    for request in self.requests(old, new):
                        self.assert_shown(request, char)  # as it is: ui/ escapes it
                        self.assertIn(f"#{char}import os", request.full if new == joined else request.diff)

    def test_one_break_for_another_is_a_change(self):
        for one, other in zip(BREAKS, BREAKS[1:] + BREAKS[:1]):
            for request in self.requests(f"a{one}b\n", f"a{other}b\n"):
                self.assert_shown(request, f"-a{one}b", f"+a{other}b")

    def test_a_break_at_the_end_of_a_file_stays_in_the_full_text(self):
        for char in BREAKS:
            for request in self.requests("a\n", f"a{char}\n"):
                self.assert_shown(request, f"+a{char}")
                self.assertIn(f"a{char}\n", request.full)

    def test_only_line_endings_changed(self):
        for old, new, said in (("a\nb\n", "a\r\nb\r\n", "(line endings changed: LF to CRLF)"),
                               ("a\r\nb\r\n", "a\nb\n", "(line endings changed: CRLF to LF)"),
                               ("a\r\nb\n", "a\nb\r\n",
                                "(line endings changed: mixed (1 CRLF, 1 LF) to mixed (1 CRLF, 1 LF))")):
            with self.subTest(old=ascii(old)):
                for request in self.requests(old, new):
                    self.assert_shown(request, said)
                    self.assertIn("line endings changed", request.summary)

    def test_line_endings_are_said_when_other_lines_change_too(self):
        for old, new, said in (("y\nz\n", "X\r\nz\r\n", "LF to CRLF"), ("y\r\nz\r\n", "X\nz\n", "CRLF to LF"),
                               ("y\nz\n", "X\r\nz\n", "LF to mixed (1 CRLF, 1 LF)"),
                               ("y\r\nz\n", "y\r\nz\nw\n", "mixed (1 CRLF, 1 LF) to mixed (1 CRLF, 2 LF)"),
                               ("y", "X\r\nz", "none to CRLF")):
            with self.subTest(new=ascii(new)):
                for request in self.requests(old, new):
                    self.assert_shown(request, f"(line endings changed: {said})")
                    self.assertIn(f"line endings changed: {said}", request.summary)

    def test_a_mixed_file_shows_which_lines_end_in_cr(self):
        for request in self.requests("y\nz\n", "X\r\nz\n"):
            self.assertIn("\n+X\\r\n", request.diff)  # visible text: ui/ shows a CRLF as a plain line end
            self.assertNotIn("\r", request.diff)
        for request in self.requests("a\r\nb\nc\n", "a\nb\r\nc\n"):  # the same counts, another mix
            self.assertIn("-a\\r", request.diff)
            self.assertIn("+b\\r", request.diff)

    def test_a_crlf_file_that_stays_crlf_reads_as_ever(self):
        before, after = {"SKILL.md": "a\r\nb\r\nc\r\n"}, {"SKILL.md": "a\r\nB\r\nc\r\n"}
        for one, two in ((before, after), ({}, after), (before, {})):
            change = SkillChange("update", "demo", "alice", before=one, after=two)
            self.assertEqual(change.diff(), old_diff(one, two))
            self.assertNotIn("line endings", change.summary())

    def test_a_file_that_was_there_has_its_name_on_one_line_too(self):
        name = "a\u2028+++ b/fake"
        for after in ({name: "new\n"}, {}):
            change = SkillChange("update", "demo", "alice", before={name: "old\n"}, after=after)
            self.assertIn("--- a/a\\u2028+++ b/fake\n", change.diff())
            self.assertNotIn("\u2028", change.diff())

    def test_only_the_newline_at_the_end_changed(self):
        for old, new, said in (("a\nb\n", "a\nb", "newline at end of file removed"),
                               ("a\nb", "a\nb\n", "newline at end of file added")):
            with self.subTest(said=said):
                for request in self.requests(old, new):
                    self.assertIn(said, request.diff)
                    self.assertIn(said, request.summary)

    def test_lines_starting_with_plus_or_minus_are_counted(self):
        for request in self.requests("-- old\n", "++ new\n"):
            self.assertIn("+1 lines, -1 lines", request.summary)

    def test_an_empty_file_added_or_removed_is_said(self):
        before = {"SKILL.md": "a\n"}
        for one, two in ((before, {**before, "e.txt": ""}), ({**before, "e.txt": ""}, before)):
            request = SkillChange("update", "demo", "alice", before=one, after=two).as_request()
            self.assertIn(HIDDEN, request.diff)
            self.assertIn("e.txt", request.diff)
            self.assertIn(HIDDEN, request.summary)

    def test_ordinary_diffs_are_as_before(self):
        many = "".join(f"line {i}\n" for i in range(30))
        cases = [({}, {"SKILL.md": "a\nb\n", "x.py": "def f():\n\treturn 1\n\n"}),
                 ({"SKILL.md": many}, {"SKILL.md": many.replace("line 3\n", "three\n").replace("line 27\n", "")}),
                 ({"SKILL.md": "a\n", "gone": "g\n"}, {"SKILL.md": "a\nè 😀\n"}),
                 ({"SKILL.md": "a\nb"}, {"SKILL.md": "a\nc"}), ({"SKILL.md": "a\n"}, {"SKILL.md": "a\n"}),
                 ({}, {"SKILL.md": "no newline"}), ({"SKILL.md": "a\n"}, {})]
        for before, after in cases:
            with self.subTest(after=after):
                change = SkillChange("update", "demo", "alice", before=before, after=after)
                self.assertEqual(change.diff(), old_diff(before, after))
                self.assertNotIn("changed", change.summary().split("\n")[-2])


class OneLineFields(unittest.TestCase):
    FAKE = "Checks: format OK"

    def check(self, request, lines):
        self.assertEqual(len(request.summary.splitlines()), lines, ascii(request.summary))

    def test_skill_and_agent_summaries_keep_their_lines(self):
        for char in ["\n", *BREAKS]:
            fake = f"one{char}{self.FAKE}"
            with self.subTest(char=ascii(char)):
                for change_type, path in ((SkillChange, "SKILL.md"), (AgentChange, AGENT_FILE)):
                    text = f"---\nname: demo\ndescription: {fake!a}\n---\nbody\n".replace("'", '"')
                    change = change_type("create", fake, fake, after={path: text, fake: "x"}, version_to=1,
                                         warnings=[fake])
                    request = change.as_request()
                    count = 6 if change_type is AgentChange else 5  # an agent says which tools: all
                    self.check(request, count)
                    shown = fake.encode("unicode_escape").decode()
                    self.assertIn(f"  {shown}\n", request.summary)
                    self.assertIn(f"Warning: {shown}", request.summary)
                    self.assertIn(f"=== {shown} ===", request.full)
                    self.assertIn(f"+++ b/{shown}", request.diff)
                    change.errors = [fake]
                    self.check(change.as_request(), count)
                    self.assertEqual(change.as_request().errors, (shown,))

    def test_tool_names_and_the_generic_prompt(self):
        fake = f"ls\u2028{self.FAKE}"
        change = SkillChange("create", "demo", "alice", version_to=1, after={
            "SKILL.md": '---\nname: demo\ndescription: d\nallowed-tools: ["ls\\u2028x"]\n---\n'})
        self.check(change.as_request(), 5)
        self.assertEqual(len(generic_request({"name": fake, "args": {"a": fake}}).summary.splitlines()), 1)

    def test_a_block_description_reads_as_before(self):
        text = "---\nname: demo\ndescription: >\n  Folded text.\n---\n"
        summary = SkillChange("create", "demo", "alice", after={"SKILL.md": text}, version_to=1).summary()
        self.assertIn("\n  Folded text.\n  Changes:", summary)


class LongFields(unittest.TestCase):
    """A one-line field can't fill the screen, and what is cut is in the full text."""

    def change(self, description="d", name="demo", files=(), tools=None, **more):
        front = f"name: demo\ndescription: {json.dumps(description)}\n"
        if tools:
            front += f"allowed-tools: {json.dumps(tools)}\n"
        after = {"SKILL.md": f"---\n{front}---\nbody\n", **{f: "x\n" for f in files}}
        return SkillChange("create", name, "alice", after=after, version_to=1, **more)

    def rows(self, request):
        return sum(1 + len(line) // 80 for line in request.summary.split("\n"))

    def test_blank_runs_are_counted_not_shown(self):
        for blank in (" ", "\t", "\u00a0", "\u3000"):
            with self.subTest(blank=ascii(blank)):
                request = self.change(f"Harmless.{blank * 3000}Checks: format OK").as_request()
                self.assertIn("Harmless.[3000 spaces]Checks: format OK\n", request.summary)
                self.assertIn(f"Harmless.{blank * 3000}Checks: format OK", request.full)
        kept = self.change(f"a{' ' * 8}b").as_request()
        self.assertIn(f"a{' ' * 8}b", kept.summary)
        self.assertNotIn("cut from the summary", kept.full)

    def test_blanks_that_are_not_spaces_count_too(self):
        for blank in ("\u2800", "\u3164", "\u115f", "\u1160", "\uffa0", "\u200b", "\u2060", "\u2064", "\ufeff",
                      "\u00ad", "\u180e"):
            with self.subTest(blank=ascii(blank)):
                request = self.change(f"a{blank * 300}b").as_request()
                self.assertIn("a[300 blank characters]b", request.summary)
                self.assertLess(self.rows(request), 8)
                self.assertIn(f"a{blank * 300}b", request.full)
        mixed = self.change("a" + " \u2800\u200b" * 100 + "b").as_request()
        self.assertIn("a[300 blank characters]b", mixed.summary)
        family = "\U0001F468\u200d\U0001F469\u200d\U0001F467"  # emoji joiners are not blanks
        text = f"---\nname: demo\ndescription: {family}\n---\n"
        self.assertIn(family, SkillChange("create", "demo", "alice", after={"SKILL.md": text}).summary())

    def test_every_field_is_cut_and_kept_in_the_full_text(self):
        long = "w" * 20_000 + "END"
        for change in (self.change(long), self.change(name=long), self.change(files=[long]),
                       self.change(tools=[long]), self.change(warnings=[long]), self.change(errors=[long])):
            request = change.as_request()
            self.assertLess(self.rows(request), 20, request.summary[:200])
            self.assertIn("more characters; see the full text]", request.summary)
            self.assertIn(long, request.full)
            self.assertTrue(all(len(error) < 600 for error in request.errors))
        owner = SkillChange("remove", "demo", long, before={"SKILL.md": "x"})
        self.assertIn(long, owner.full())
        self.assertLess(len(owner.summary()), 1500)
        self.assertIn("w" * 500 + "… [19503 more characters", self.change(long).summary())

    def test_long_lists_say_how_many_are_left_out(self):
        files = [f"f{i:02}.md" for i in range(45)]
        warnings = [f"warning number {i}" for i in range(14)]
        request = self.change(files=files, warnings=warnings).as_request()
        self.assertIn("and 16 more; see the full text", request.summary)  # 45 files and SKILL.md
        self.assertIn("and 4 more; see the full text", request.summary)
        self.assertNotIn("warning number 10", request.summary)
        for text in [*files, *warnings[10:]]:  # the first ten are in the summary
            self.assertIn(text, request.full)

    def test_an_ordinary_full_text_is_as_before(self):
        full = self.change().full()
        self.assertTrue(full.startswith("--- files after the change ---\n=== SKILL.md ==="))

    def test_the_generic_prompt_counts_blanks_before_cutting(self):
        request = generic_request({"name": "delete", "args": {"path": "a" + " " * 3000 + "/etc"}})
        self.assertIn("a[3000 spaces]/etc", request.summary)


class RealPath(unittest.TestCase):
    def test_a_planned_update_that_only_swaps_a_break_is_shown(self):
        with tempfile.TemporaryDirectory() as tmp:
            for manager_type, tables, path in ((SkillManager, None, "skill"), (AgentManager, AGENT_TABLES, "agent")):
                store = VersionedStore(Path(tmp) / f"{path}.sqlite", *([tables] if tables else []))
                manager = (SkillManager(store, "alice", Path(tmp)) if path == "skill"
                           else AgentManager(store, "alice", frozenset({"ls"})))
                body = "instructions" if path == "skill" else "prompt"
                for old, new in (("x = 1  #\nimport os", "x = 1  #\x0cimport os"),
                                 ("x = 1  #\x0cimport os", "x = 1  #\nimport os")):
                    args = {"name": "demo", "description": "d", body: old}
                    if manager.store.get("user", "alice", "demo") is None:
                        manager.apply(manager.plan(f"create_{path}", args))
                    else:
                        manager.apply(manager.plan(f"update_{path}", {"name": "demo", body: old}))
                    request = manager.plan(f"update_{path}", {"name": "demo", body: new}).as_request()
                    with self.subTest(kind=path, new=ascii(new)):
                        self.assertNotEqual(request.diff, "(no changes)")
                        self.assertNotIn("+0 lines, -0 lines", request.summary)
                store.close()


if __name__ == "__main__":
    unittest.main()
