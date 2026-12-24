"""What is committed: the changelogs and the version agree, and nothing private is tracked."""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import release_notes  # noqa: E402

PRIVATE = re.compile(r"^(data|demo_workspace|evals/out)/|(^|/)\.env$|\.(sqlite3?|db)(-\w+)?$")
KEY = re.compile(r"\b(?:nvapi-|sk-)[\w-]{20,}|\bgh[pousr]_\w{30,}|\bAKIA[0-9A-Z]{16}\b")
HOME = re.compile(r"(?i)\b[a-z]:[/\\]+users[/\\]+(?!<|you\b|name\b|alice\b|me\b)\w+")
MADE_UP = re.compile(r"(?i)secret|evalonly|abcdef")  # every made-up key in the tests has one of these


def tracked() -> list[str]:
    done = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, timeout=30)
    if done.returncode:
        raise unittest.SkipTest("not a git checkout")
    return [name for name in done.stdout.decode("utf-8").split("\0") if name]


class ChangelogTests(unittest.TestCase):
    FOLDER = ROOT / "changelogs"

    def test_this_version_has_its_file_and_it_is_the_newest(self):
        self.assertTrue(release_notes.notes(release_notes.project_version()))
        newest = max((p.stem for p in self.FOLDER.glob("v*.md")), key=lambda v: tuple(map(int, v[1:].split("."))))
        self.assertEqual(newest, release_notes.project_version())

    def test_the_index_lists_every_file_newest_first_with_its_date(self):
        files = [release_notes.read_changelog(p)[:2] for p in self.FOLDER.glob("v*.md")]
        files.sort(key=lambda f: tuple(map(int, f[0][1:].split("."))), reverse=True)
        index = re.findall(r"^\| \[(v[\d.]+)\]\(\1\.md\) \| ([\d-]+) \| \S.* \|$",
                           (self.FOLDER / "README.md").read_text(encoding="utf-8"), re.M)
        self.assertEqual(index, files)

    def test_another_tag_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "pyproject.toml says"):
            release_notes.notes("v0.0.1")

    def test_a_wrong_title_or_an_empty_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "v1.0.0.md"
            for text, said in (("# v1.0.1 (2026-01-01)\n\n- a\n", "must begin with"),
                               ("- a\n", "must begin with"), ("# v1.0.0 (2026-01-01)\n\n", "says nothing")):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaisesRegex(SystemExit, said):
                    release_notes.read_changelog(path)


class PrivateFilesTests(unittest.TestCase):
    def test_no_data_settings_or_database_is_tracked(self):
        self.assertEqual([name for name in tracked() if PRIVATE.search(name)], [])

    def test_no_key_or_home_folder_in_a_tracked_file(self):
        found = []
        for name in tracked():
            path = ROOT / name
            if name == "tests/test_repository.py" or not path.is_file():
                continue
            text = path.read_bytes().decode("utf-8", "ignore")
            tests = name.startswith(("tests/", "evals/"))
            keys = [k for k in KEY.findall(text) if not (tests and MADE_UP.search(k))]
            # Only where and what kind: a real key must not end up in the log of a public CI run.
            if keys:
                found.append(f"{name}: {len(keys)} text(s) shaped like a key")
            if not tests and HOME.search(text):
                found.append(f"{name}: a user's home folder")
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
