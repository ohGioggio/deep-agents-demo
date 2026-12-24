"""--index-docs: an error about the user's documents is one line and exit 1."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from deep_agents_demo.config import Settings
from deep_agents_demo.features.documents.index import DocumentIndex
from deep_agents_demo.ui.cli import commands


class IndexDocsErrorTests(unittest.TestCase):
    def index_docs(self, files):
        """(exit code or the exception's type, stderr, stdout) of --index-docs over ``files``."""
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        docs = Path(tmp.name) / "docs"
        docs.mkdir()
        for name, content in files.items():
            (docs / name).write_bytes(content)
        index = DocumentIndex(Path(tmp.name), MagicMock())
        out, err = io.StringIO(), io.StringIO()
        with patch.object(commands, "document_index", return_value=index), \
                patch.object(commands, "prepare_workspace"), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                commands.index_docs(Settings.from_env({}), docs)
                code = None
            except SystemExit as stop:
                code = stop.code
            except Exception as error:
                code = type(error)
        return code, err.getvalue(), out.getvalue()

    def test_no_documents(self):
        self.assertEqual(self.index_docs({}),
                         (1, "No nonempty .md or .txt documents; existing index preserved.\n", ""))

    def test_a_document_over_2_mb(self):
        self.assertEqual(self.index_docs({"big.md": b"x" * 2_000_001}),
                         (1, "Document exceeds 2 MB: big.md\n", ""))

    def test_another_error_keeps_its_traceback(self):
        self.assertIs(self.index_docs({"latin.txt": b"caf\xe9"})[0], UnicodeDecodeError)


if __name__ == "__main__":
    unittest.main()
