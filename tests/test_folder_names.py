"""One rule for a user's folder, everywhere a user has one; and file names every system can hold."""
import tempfile
import unittest
from pathlib import Path

from deep_agents_demo.features.images.uploads import Uploads
from deep_agents_demo.features.skills.manager import SkillManager
from deep_agents_demo.persistence.files import unportable_path, user_folder

LOOK_ALIKES = [("mario rossi", "mario_rossi"), ("Alice", "alice"), ("a@b", "a_b")]


class UserFolderTests(unittest.TestCase):
    def test_look_alike_users_never_share_a_folder_even_ignoring_case(self):
        for one, two in LOOK_ALIKES:
            with self.subTest(one=one):
                self.assertNotEqual(user_folder(one).lower(), user_folder(two).lower())

    def test_a_plain_lowercase_name_keeps_its_folder(self):
        for name in ("default", "mario_rossi", "tools-check"):
            self.assertEqual(user_folder(name), name)

    def test_uploads_and_skills_follow_the_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            for one, two in LOOK_ALIKES:
                with self.subTest(one=one):
                    self.assertNotEqual(Uploads(Path(tmp), one).folder, Uploads(Path(tmp), two).folder)
                    self.assertNotEqual(SkillManager(None, one, Path(tmp)).folder,
                                        SkillManager(None, two, Path(tmp)).folder)


class UnportablePathTests(unittest.TestCase):
    def test_names_windows_cannot_hold_are_refused(self):
        for rel in ("steps?.md", "Re: invoice.md", "references/when: x.md", "NUL", "nul.txt", "a/COM1.log",
                    "a\\b.md", "end.", "end ", "tab\there.md", "x|y", "NUL .txt"):
            with self.subTest(rel=rel):
                self.assertIsNotNone(unportable_path(rel))

    def test_normal_names_pass(self):
        for rel in ("SKILL.md", "references/a b.md", "città.md", "v1.0/report-2.md", "console.md", "com10.txt",
                    ".hidden", "null.json"):
            with self.subTest(rel=rel):
                self.assertIsNone(unportable_path(rel))


if __name__ == "__main__":
    unittest.main()
