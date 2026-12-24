"""/files diff when a kept version was removed from disk: say that, not that the list can't be read."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.ui.cli.session import ChatSession


class MissingVersionTests(unittest.TestCase):
    def test_a_missing_kept_version_is_named(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        outputs = OutputStore(Path(tmp.name))
        for text in (b"one\n", b"two\n"):
            outputs.save("al", "c1", "plan.md", text)
        (outputs.folder("al", "c1") / ".versions" / "plan.md.v1").unlink()
        said, chats = [], MagicMock()
        chats.user = "al"
        session = ChatSession(chats, "c1", say=said.append, outputs=outputs)
        session.handle("/files diff plan.md")
        self.assertEqual(said, ["The saved copy of plan.md v1 is missing, so it can't be compared (see /files)."])
        self.assertTrue(session.failed)


if __name__ == "__main__":
    unittest.main()
