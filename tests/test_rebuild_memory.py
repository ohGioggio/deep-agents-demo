"""Changing the embedding model: the old vectors are never searched, and the memories are indexed again."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from qdrant_client import QdrantClient, models

from deep_agents_demo.config import Settings
from deep_agents_demo.features.documents.index import DocumentError, DocumentIndex
from deep_agents_demo.features.memory import rebuild
from deep_agents_demo.features.memory.rebuild import RebuildError, count_memories, rebuild_memories
from deep_agents_demo.features.memory.service import MemoryService, close_memory, make_memory
from deep_agents_demo.ui.cli import commands

WORDS = ("milan", "dog", "plane")


class Model:
    """Made-up embeddings: one number per known word, then zeros up to ``size``."""

    def __init__(self, name, size, fail_after=None):
        self.model, self.size, self.fail_after, self.calls = name, size, fail_after, 0
        self.closed = False

    def _embed(self, texts, mode="passage"):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt
        return [[float(w in t.lower()) for w in WORDS] + [0.1] * (self.size - 3) for t in texts]

    def embed_documents(self, texts):
        return self._embed(texts)

    def embed_query(self, text):
        return self._embed([text])[0]

    def close(self):
        self.closed = True


def settings(name, size):
    return Settings.from_env({"OPENAI_API_KEY": "made-up", "EMBEDDING_MODEL": name, "EMBEDDING_DIMENSIONS": str(size)})


class Memories(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)

    def opened(self, model):
        s = settings(model.model, model.size)
        memory = make_memory(self.data, s.memory, s.embeddings, model)
        self.addCleanup(close_memory, memory)
        return memory

    def save(self, model, count=3):
        memory = self.opened(model)
        for i in range(count):
            memory.add(f"{WORDS[i % 3]} number {i}", user_id=("alice", "bob")[i % 2], infer=False)
        close_memory(memory)

    def contents(self):
        client = QdrantClient(path=str(self.data / "memory_vectors"))
        try:
            return {c.name: {p.id: p.payload for p in client.scroll(c.name, limit=1000)[0]}
                    for c in client.get_collections().collections}
        finally:
            client.close()


class RebuildTests(Memories):
    def test_another_model_is_refused_until_the_rebuild(self):
        self.save(Model("old", 4), count=70)
        before = self.contents()
        for new in (Model("new", 6), Model("new", 4)):  # another size, and the same size
            with self.subTest(size=new.size):
                memory = self.opened(new)
                with self.assertRaisesRegex(ValueError, "--rebuild-memory"):
                    MemoryService(memory, "alice").search("dog")
                self.assertTrue(MemoryService(memory, "alice").list(), "they can still be listed")
                close_memory(memory)
        count, backup = rebuild_memories(self.data, Model("new", 6), "new", 6)
        self.assertEqual(70, count)
        self.assertTrue(backup.is_dir())
        self.assertEqual(before, self.contents())
        hits = MemoryService(self.opened(Model("new", 6)), "alice").search("plane")
        self.assertIn("plane", hits[0]["memory"])

    def test_a_local_model_opens_the_memories(self):
        s = Settings.from_env({"OPENAI_API_KEY": "made-up", "EMBEDDING_PROVIDER": "local",
                               "EMBEDDING_MODEL_FILE": "new.gguf", "EMBEDDING_DIMENSIONS": "6"})
        with mock.patch.dict("os.environ"):
            for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
                os.environ.pop(name, None)
            memory = make_memory(self.data, s.memory, s.embeddings, Model("new", 6))
        self.addCleanup(close_memory, memory)
        MemoryService(memory, "alice").search("dog")

    def test_the_backup_works_with_the_old_model(self):
        self.save(Model("old", 4))
        _, backup = rebuild_memories(self.data, Model("new", 6), "new", 6)
        (self.data / "memory_vectors").rename(self.data / "aside")
        backup.rename(self.data / "memory_vectors")
        (self.data / "memory_index.json").unlink()
        self.assertTrue(MemoryService(self.opened(Model("old", 4)), "alice").search("milan"))

    def test_an_index_from_before_the_records(self):
        self.save(Model("old", 4))
        (self.data / "memory_index.json").unlink()
        memory = self.opened(Model("new", 6))
        with self.assertRaisesRegex(ValueError, "another model"):
            MemoryService(memory, "alice").search("dog")
        close_memory(memory)
        self.assertTrue(MemoryService(self.opened(Model("old", 4)), "alice").search("plane"))

    def test_keyword_vectors_and_linked_names_are_kept(self):
        client = QdrantClient(path=str(self.data / "memory_vectors"))
        sparse = models.SparseVector(indices=[3, 7], values=[0.5, 1.5])
        for name in ("user_memories", "user_memories_entities"):
            client.create_collection(name, vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
                                     sparse_vectors_config={"bm25": models.SparseVectorParams()})
            client.upsert(name, [models.PointStruct(id=1, vector={"": [1, 0, 0, 0], "bm25": sparse},
                                                    payload={"data": "dog", "user_id": "alice"}),
                                 models.PointStruct(id=2, vector=[1, 0, 0, 0], payload={"data": "milan"})])
        client.close()
        rebuild_memories(self.data, Model("new", 6), "new", 6)
        client = QdrantClient(path=str(self.data / "memory_vectors"))
        self.addCleanup(client.close)
        for name in ("user_memories", "user_memories_entities"):
            first, second = client.retrieve(name, [1, 2], with_vectors=True)
            self.assertEqual(sparse, first.vector["bm25"])
            self.assertEqual(6, len(first.vector[""]))
            self.assertEqual(6, len(second.vector[""] if isinstance(second.vector, dict) else second.vector))

    def test_a_stop_or_a_failure_changes_nothing(self):
        self.save(Model("old", 4), count=70)
        before = self.contents()
        for model, error in ((Model("new", 6, fail_after=1), KeyboardInterrupt), (Model("new", 5), RebuildError)):
            with self.subTest(error=error), self.assertRaises(error):
                rebuild_memories(self.data, model, "new", 6)
            self.assertEqual(before, self.contents())
            self.assertEqual("old", json.loads((self.data / "memory_index.json").read_text())["model"])
        real = Path.rename

        def blocked(path, target):
            if path.name.endswith(".new"):
                raise PermissionError("in use")
            return real(path, target)
        with mock.patch.object(Path, "rename", blocked), self.assertRaises(PermissionError):
            rebuild_memories(self.data, Model("new", 6), "new", 6)
        self.assertEqual(before, self.contents())

    def test_an_incomplete_index_is_never_used(self):
        self.save(Model("old", 4))
        before, real = self.contents(), rebuild._contents
        with mock.patch.object(rebuild, "_contents", lambda client, name: dict(list(real(client, name).items())[
                :1 if client._client.location.endswith(".new") else None])), \
                self.assertRaisesRegex(RebuildError, "not complete"):
            rebuild_memories(self.data, Model("new", 6), "new", 6)
        self.assertEqual(before, self.contents())

    def test_memories_in_use(self):
        self.save(Model("old", 4))
        self.opened(Model("old", 4))
        with self.assertRaisesRegex(RebuildError, "Close the app"):
            count_memories(self.data)


class CommandTests(Memories):
    def run_command(self, model, answer="y", yes=False):
        s, out, asked = mock.Mock(wraps=settings(model.model, model.size)), io.StringIO(), []
        s.embeddings, s.paths.data = settings(model.model, model.size).embeddings, self.data

        def ask(question):
            asked.append(question)
            return answer
        with mock.patch.object(commands, "embeddings", return_value=model), redirect_stdout(out), redirect_stderr(out):
            commands.rebuild_memory(s, yes=yes, ask=ask)
        self.assertTrue(model.closed)
        return out.getvalue(), asked

    def test_it_asks_first(self):
        self.save(Model("old", 4))
        out, asked = self.run_command(Model("new", 6), answer="n")
        self.assertIn("3 memories", asked[0])
        self.assertIn("Nothing was changed", out)
        out, _ = self.run_command(Model("new", 6))
        self.assertIn("Indexed 3 memories with new", out)

    def test_nothing_saved(self):
        out, asked = self.run_command(Model("new", 6))
        self.assertEqual([], asked)
        self.assertIn("No memories", out)


class DocumentTests(unittest.TestCase):
    def test_documents_of_another_model_are_not_searched(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            folder = Path(tmp) / "docs"
            folder.mkdir()
            (folder / "a.md").write_text("the dog")
            index = DocumentIndex(Path(tmp), Model("old", 4))
            index.index(folder)
            self.assertIn("the dog", index.search("dog"))
            for other in (Model("new", 4), Model("new", 6)):
                index.embeddings = other
                with self.assertRaisesRegex(DocumentError, "--index-docs"):
                    index.search("dog")
            index.index(folder)
            self.assertIn("the dog", index.search("dog"))
            index.close()


if __name__ == "__main__":
    unittest.main()
