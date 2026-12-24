"""file.write refuses names the disk can't hold and a resumed write makes one file; report titles and
headings are text, not Markdown."""
import json
import os
import time
import unittest

import test_pipeline_engine as engine
import test_pipeline_files as files
from test_pipeline_engine import StubModel, start

from deep_agents_demo.features.pipelines.folder import ChatFolder, PathError
from deep_agents_demo.features.pipelines.ops import CATALOG, NodeFailed

WRITE = {"schema_version": 1, "nodes": [{"id": "w", "op": "file.write@1", "args": {"path": "out/r.md",
         "content": "hi"}}], "control": {"start": "w"}, "outputs": {"p": {"$ref": "nodes.w.path"}}}


class ResumeTests(unittest.TestCase):
    setUp, runner = engine.EngineTests.setUp, engine.EngineTests.runner

    def test_a_write_stopped_and_resumed_makes_one_file(self):
        holder = {}

        class StopAfterWrite(ChatFolder):
            def write_new(self, *args, **kwargs):
                path = super().write_new(*args, **kwargs)
                if stop := holder.pop("stop", None):
                    stop()
                    time.sleep(0.3)  # still running while the runner ends the run
                return path

        self.folder = StopAfterWrite(self.folder.backend, "", "local", self.files)
        runner = self.runner(StubModel())
        holder["stop"] = runner.stop
        first = runner.run(start(WRITE, {}))
        self.assertEqual(first.status, "stopped", first.error)
        for _ in range(100):
            again = self.runner(StubModel()).run({"action": "resume", "run_id": first.run_id})
            if (again.error or {}).get("code") != "already_running":
                break
            time.sleep(0.05)
        self.assertEqual((again.status, again.outputs), ("completed", {"p": "out/r.md"}), again.error)
        self.assertEqual(sorted(p.name for p in (self.files / "out").iterdir()), ["r.md"])


class MemoTests(unittest.TestCase):
    setUp, run_op, attach, memo_ctx = (files.OpTests.setUp, files.OpTests.run_op, files.OpTests.attach,
                                       files.OpTests.memo_ctx)

    def test_a_rerun_returns_the_name_it_chose(self):
        self.backend.files["/b/out/r.md"] = b"someone else's"
        self.memo_ctx()
        first = self.run_op("file.write@1", path="out/r.md", content="hi")
        self.assertEqual(first["path"], "out/r-2.md")
        self.assertEqual(self.run_op("file.write@1", path="out/r.md", content="hi"), first)
        self.assertEqual(sorted(k for k in self.backend.files if k.startswith("/b/out/")),
                         ["/b/out/r-2.md", "/b/out/r.md"])

    def test_a_rerun_with_other_content_or_a_lost_file_writes(self):
        self.memo_ctx()
        self.run_op("file.write@1", path="out/r.md", content="hi")
        self.assertEqual(self.run_op("file.write@1", path="out/r.md", content="new")["path"], "out/r-2.md")
        del self.backend.files["/b/out/r-2.md"]
        self.assertEqual(self.run_op("file.write@1", path="out/r.md", content="new")["path"], "out/r-2.md")

    def test_a_rerun_attachment_copy_is_one_file(self):
        self.attach()
        self.memo_ctx()
        first = self.run_op("file.move@1", file="a1", to_folder="review")
        self.assertEqual(self.run_op("file.move@1", file="a1", to_folder="review"), first)
        self.assertNotIn("/b/review/f-2.txt", self.backend.files)


class NameTests(unittest.TestCase):
    setUp, runner = engine.EngineTests.setUp, engine.EngineTests.runner

    @unittest.skipUnless(os.name == "nt", "NTFS names")
    def test_names_windows_cannot_hold_are_refused(self):
        for name in ("Re: invoice.md", "a?.md", "NUL", "out/con.txt", "x.", "dir /a.md"):
            with self.assertRaises(PathError, msg=name):
                self.folder.write_new(name, b"hello")
        self.assertEqual(list(self.files.iterdir()), [self.files / "inbox"])
        for name in ("Re - invoice.md", "nullable.md", "a.b/c d.md", ".env.example", "console.txt"):
            self.assertEqual(self.folder.write_new(name, b"hello"), name)

    @unittest.skipUnless(os.name == "nt", "NTFS names")
    def test_the_node_fails_with_bad_path(self):
        d = json.loads(json.dumps(WRITE))
        d["nodes"][0]["args"]["path"] = "Re: invoice.md"
        result = self.runner(StubModel()).run(start(d, {}))
        self.assertEqual((result.status, result.error["code"]), ("failed", "bad_path"))
        self.assertIn("':'", result.error["message"])


def render(title, sections, fmt="markdown"):
    return CATALOG["report.render@1"].run(None, {"format": fmt, "title": title, "sections": sections})["content"]


class ReportHeadingTests(unittest.TestCase):
    def test_title_and_headings_are_text_on_one_line(self):
        out = render("x\n\n![p](http://e/x.png)\n# big", [{"heading": "h\r\n# i <b>", "value": "v"}])
        self.assertEqual([line[:3] for line in out.splitlines() if line.startswith("#")], ["# x", "## "])
        self.assertNotIn("![p](", out)
        self.assertNotIn(" <b>", out)

    def test_a_closing_hash_stays(self):
        self.assertIn("# C \\#\n", render("C #", []))
        self.assertIn("# C#\n", render("C#", []))

    def test_plain_titles_are_byte_for_byte_the_same(self):
        out = render("Triage: my_file (2).txt", [{"heading": "Draft answer - 1. part", "value": "v"}])
        self.assertEqual(out, "# Triage: my_file (2).txt\n\n## Draft answer - 1. part\n\nv\n")

    def test_json_stays_raw(self):
        out = json.loads(render("a*b\nc", [{"heading": "h_", "value": 1}], "json"))
        self.assertEqual(out, {"title": "a*b\nc", "sections": {"h_": 1}})

    def test_a_missing_section_key_is_a_node_error(self):
        with self.assertRaises(NodeFailed):
            render("t", [{"heading": "h"}])


if __name__ == "__main__":
    unittest.main()
