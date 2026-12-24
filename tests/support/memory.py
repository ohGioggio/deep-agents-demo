"""A stand-in for mem0, fake embeddings and a model that records the system prompts."""
import itertools

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

from deep_agents_demo.features.memory.service import MemoryService
from deep_agents_demo.features.memory.tools import memory_tools

HEADER = "## Recalled memories about this user"


class FakeMemory:
    """Just enough of mem0.Memory: per-user storage and word-overlap search.

    ``search_hits`` replaces the overlap search with fixed hits; ``search_error`` makes search raise.
    Every search's arguments are recorded in ``search_kwargs``."""

    def __init__(self, rewrite=None):
        self.items, self.ids, self.rewrite = {}, itertools.count(1), rewrite
        self.add_calls = self.search_calls = self.get_all_calls = 0
        self.infers = []
        self.search_kwargs, self.search_hits, self.search_error = [], None, None

    def seed(self, user_id, text):
        memory_id = f"m{next(self.ids)}"
        self.items[memory_id] = {"id": memory_id, "memory": text, "user_id": user_id}
        return memory_id

    def add(self, messages, user_id, infer=True):
        self.add_calls += 1
        self.infers.append(infer)
        text = messages[-1]["content"]
        text = self.rewrite(text) if self.rewrite else text
        memory_id = self.seed(user_id, text)
        return {"results": [{"id": memory_id, "memory": text, "event": "ADD"}]}

    def search(self, query, filters, top_k, threshold=None):
        self.search_calls += 1
        self.search_kwargs.append({"filters": filters, "top_k": top_k, "threshold": threshold})
        if self.search_error:
            raise self.search_error
        if self.search_hits is not None:
            return {"results": self.search_hits}
        # Overlapping words score 0.9, others 0.1; like Mem0, a threshold drops hits below it
        # (no threshold: 0.5, so only overlapping hits; threshold=0.0: every memory, best first).
        words = set(query.lower().split())
        hits = [dict(i, score=0.9 if words & set(i["memory"].lower().split()) else 0.1)
                for i in self.items.values() if i["user_id"] == filters["user_id"]]
        floor = 0.5 if threshold is None else threshold
        hits = sorted((h for h in hits if h["score"] >= floor), key=lambda h: -h["score"])
        return {"results": hits[:top_k]}

    def get_all(self, filters, top_k):
        self.get_all_calls += 1
        return {"results": [i for i in self.items.values() if i["user_id"] == filters["user_id"]][:top_k]}

    def get(self, memory_id):
        return self.items.get(memory_id)

    def update(self, memory_id, data):
        self.items[memory_id]["memory"] = data
        return {"message": "Memory updated successfully!"}

    def delete(self, memory_id):
        del self.items[memory_id]


def tools_for(memory, user="alice", recall_tool=True):
    return {t.__name__: t for t in memory_tools(MemoryService(memory, user), recall_tool=recall_tool)}


class SystemPromptRecordingModel(FakeMessagesListChatModel):
    """Answers without tools and records the system prompt of every call."""
    systems: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.systems.append(next((m for m in messages if m.type == "system"), None))
        return super()._generate(messages, stop, run_manager, **kwargs)


class KeywordEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [1.0, 0.0] if "uv" in text.lower() else [0.0, 1.0]
