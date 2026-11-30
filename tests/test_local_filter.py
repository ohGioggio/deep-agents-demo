import tempfile
import unittest
from pathlib import Path

from deepagents.backends import FilesystemBackend

from deep_agents_demo.features.sandbox.local_filter import UserScopedBackend


class UserScopedBackendTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        files = {
            "uploads/alice/x.png": "alice image", "uploads/bob/x.png": "bob image secret",
            "user-skills/alice/s/SKILL.md": "alice skill", "user-skills/bob/s/SKILL.md": "bob skill secret",
            "skills/s/SKILL.md": "shared skill", "memories/m.md": "shared memory",
            "rooms/bob/r.json": "bob room secret", "private/p.txt": "hidden secret",
            "top.txt": "root secret",
        }
        for name, text in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.backend = UserScopedBackend(FilesystemBackend(root_dir=str(self.root), virtual_mode=True), "alice")

    def test_reads_own_and_shared(self):
        self.assertIsNone(self.backend.read("/uploads/alice/x.png").error)
        self.assertIn("shared skill", self.backend.read("/skills/s/SKILL.md").file_data["content"])

    def test_refuses_other_users_and_escapes(self):
        for path in ["/uploads/bob/x.png", "/uploads/alice/../bob/x.png", "/user-skills/./bob/s/SKILL.md",
                     "//uploads/bob/x.png", "/uploads/alice/../../private/p.txt", "/private/p.txt",
                     "/top.txt", "/../uploads/bob/x.png", "/rooms/bob/r.json"]:
            with self.subTest(path=path):
                result = self.backend.read(path)
                self.assertIsNone(result.file_data)
                self.assertIn("not found", result.error)

    def test_ls_root_and_per_user_top(self):
        tops = {e["path"].strip("/") for e in self.backend.ls("/").entries}
        self.assertEqual(tops, {"uploads", "user-skills", "skills", "memories", "rooms"})
        self.assertEqual({e["path"].strip("/") for e in self.backend.ls("/uploads").entries}, {"uploads/alice"})
        self.assertEqual(self.backend.ls("/uploads/bob").entries, [])
        self.assertEqual(self.backend.ls("/private").entries, [])

    def test_glob_and_grep_are_filtered(self):
        found = {m["path"] for m in self.backend.glob("**/*.png").matches}
        self.assertEqual(found, {"/uploads/alice/x.png"})
        self.assertEqual(self.backend.grep("secret").matches, [])
        self.assertEqual(self.backend.grep("secret", "/uploads/bob").matches, [])
        self.assertEqual([m["path"] for m in self.backend.grep("alice image").matches], ["/uploads/alice/x.png"])

    def test_writes_and_edits(self):
        self.assertIsNone(self.backend.write("/uploads/alice/new.txt", "hi").error)
        self.assertTrue((self.root / "uploads/alice/new.txt").exists())
        for path in ["/uploads/bob/new.txt", "/uploads/alice/../bob/new.txt", "/other.txt"]:
            with self.subTest(path=path):
                self.assertIsNotNone(self.backend.write(path, "x").error)
        self.assertFalse((self.root / "uploads/bob/new.txt").exists())
        self.assertIsNotNone(self.backend.edit("/uploads/bob/x.png", "bob", "evil").error)
        self.assertEqual((self.root / "uploads/bob/x.png").read_text(), "bob image secret")

    def test_upload_and_download(self):
        up = self.backend.upload_files([("/uploads/alice/u.bin", b"1"), ("/uploads/bob/u.bin", b"2")])
        self.assertEqual([r.error for r in up], [None, "permission_denied"])
        down = self.backend.download_files(["/uploads/alice/x.png", "/uploads/bob/x.png"])
        self.assertEqual([(r.content, r.error) for r in down],
                         [(b"alice image", None), (None, "file_not_found")])

    def test_structural_folders_are_list_only(self):
        for path in ["/uploads", "/uploads/alice", "/skills", "/", "/user-skills"]:
            with self.subTest(path=path):
                self.assertIsNotNone(self.backend.delete(path).error)
        for path in ["/uploads/x", "/uploads/alice", "/"]:
            with self.subTest(path=path):
                self.assertIsNotNone(self.backend.write(path, "x").error)
        self.assertIsNotNone(self.backend.upload_files([("/uploads/alice", b"x")])[0].error)
        self.assertIsNotNone(self.backend.download_files(["/uploads/alice"])[0].error)
        self.assertIsNone(self.backend.read("/uploads").file_data)
        self.assertTrue((self.root / "uploads/bob/x.png").exists())
        self.assertTrue((self.root / "uploads/alice/x.png").exists())
        self.assertTrue((self.root / "skills").is_dir())
        self.assertIsNone(self.backend.delete("/uploads/alice/x.png").error)
        self.assertFalse((self.root / "uploads/alice/x.png").exists())

    def test_shared_folders_are_read_only_except_file_memory(self):
        for path in ["/skills/s/SKILL.md", "/sandbox-skills/new.md", "/agents/a.md"]:
            with self.subTest(path=path):
                self.assertIsNotNone(self.backend.write(path, "x").error)
                self.assertIsNotNone(self.backend.edit(path, "shared", "x").error)
                self.assertIsNotNone(self.backend.delete(path).error)
                self.assertEqual(self.backend.upload_files([(path, b"x")])[0].error, "permission_denied")
        self.assertEqual((self.root / "skills/s/SKILL.md").read_text(), "shared skill")
        self.assertIsNone(self.backend.write("/memories/AGENTS.md", "prefs").error)

    def test_symlink_into_another_users_folder_is_refused(self):
        link = self.root / "uploads/alice/link"
        try:
            link.symlink_to(self.root / "uploads/bob", target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not permitted here")
        self.assertIsNone(self.backend.read("/uploads/alice/link/x.png").file_data)
        self.assertIsNotNone(self.backend.write("/uploads/alice/link/new.txt", "x").error)
        self.assertEqual(self.backend.ls("/uploads/alice/link").entries, [])
        self.assertFalse(any("link" in e["path"] for e in self.backend.ls("/uploads/alice").entries))
        self.assertEqual([m["path"] for m in self.backend.glob("**/*.png").matches], ["/uploads/alice/x.png"])
        self.assertEqual(self.backend.grep("secret").matches, [])

    def test_dotdot_is_refused_cleanly(self):
        for path in ["/uploads/alice/..", "/uploads/alice/../bob", "/.."]:
            with self.subTest(path=path):
                self.assertEqual(self.backend.ls(path).entries, [])
                self.assertIsNotNone(self.backend.read(path).error)
                self.assertIsNotNone(self.backend.write(path, "x").error)
                self.assertEqual(self.backend.glob("*", path).matches, [])
                self.assertEqual(self.backend.grep("x", path).matches, [])

    def test_tilde_in_a_name_is_fine(self):
        self.assertIsNone(self.backend.write("/uploads/alice/file~1.md", "tilde").error)
        self.assertIsNone(self.backend.read("/uploads/alice/file~1.md").error)

    def test_make_backend_scopes_local_mode_by_user(self):
        import contextlib
        from deep_agents_demo.config import SandboxSettings
        from deep_agents_demo.features.sandbox.providers import make_backend
        with contextlib.ExitStack() as stack:
            setup = make_backend(SandboxSettings(provider="none"), self.root, self.root, stack)
            self.assertIsNone(setup.backend.read("/uploads/bob/x.png").error)  # no user: no filtering
            scoped = make_backend(SandboxSettings(provider="none"), self.root, self.root, stack, user="alice")
            self.assertIsNotNone(scoped.backend.read("/uploads/bob/x.png").error)
            self.assertIsNotNone(setup.for_user("alice").read("/uploads/bob/x.png").error)


if __name__ == "__main__":
    unittest.main()
