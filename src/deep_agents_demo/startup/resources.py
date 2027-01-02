"""What is opened once per process and shared by every user's runtime.

A local Qdrant folder can be opened by only one client per process, so Mem0 (and
the document index) must be opened once, then shared: each user's runtime gets a
``MemoryService`` for its own user id on the same store. The stores and the
checkpointer are shared the same way. Everything is closed by ``close()`` (or by
leaving the ``with`` block), in reverse order of opening.
"""
import sqlite3
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field

from langgraph.checkpoint.sqlite import SqliteSaver

from deep_agents_demo.config import Settings, SettingsError
from deep_agents_demo.core.decisions import LoggedDecisionModel
from deep_agents_demo.core.secrets import redact
from deep_agents_demo.features.documents.index import DocumentIndex
from deep_agents_demo.features.memory.service import close_memory, make_memory
from deep_agents_demo.features.sandbox.providers import BackendSetup, make_backend
from deep_agents_demo.persistence.attachments import AttachmentStore
from deep_agents_demo.persistence.decisions import DecisionLog
from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore
from deep_agents_demo.persistence.runs import RunStore
from deep_agents_demo.persistence.versioned_store import AGENT_TABLES, PIPELINE_TABLES, VersionedStore
from deep_agents_demo.providers.embeddings import CompatibleEmbeddings
from deep_agents_demo.providers.rate_limit import rate_limiter

Notify = Callable[[str], None]


def _quiet(*_args, **_kwargs) -> None:
    return None


def embeddings(settings: Settings, warn: Notify | None = None) -> CompatibleEmbeddings:
    """The embeddings client; ``warn`` receives retry warnings."""
    problem = settings.embedding_key_problem()
    if problem:
        raise SettingsError(problem)
    return CompatibleEmbeddings.from_settings(settings.embeddings, rate_limiter(settings.requests_per_minute),
                                              notify=warn, timeout=settings.request_timeout)


def decider_problem(settings: Settings) -> str | None:
    """Why the decision model is not available (off, or no key), or None when it is."""
    decider = settings.decider
    if not decider.enabled:
        return "The decision model is off. Set DECIDER_ENABLED=true in .env to turn it on."
    if not decider.api_key:
        return ("DECIDER_ENABLED is on but there is no key for the decision model. Set DECIDER_API_KEY "
                "(the chat key is reused only when OPENAI_BASE_URL is on the same https origin as DECIDER_BASE_URL).")
    return None


def make_decider(settings: Settings, warn: Notify | None = None, client=None, sleep=None):
    """The decision model, or None when it is off or has no key. Makes no request."""
    if decider_problem(settings) is not None:
        return None
    from deep_agents_demo.providers.decisions import HttpDecisionModel
    options = {"sleep": sleep} if sleep is not None else {}
    return HttpDecisionModel(settings.decider, client=client, limiter=rate_limiter(settings.requests_per_minute),
                             notify=warn, **options)


def document_index(settings: Settings, warn: Notify | None = None) -> DocumentIndex:
    return DocumentIndex(settings.paths.data, embeddings(settings, warn), close_embeddings=True)


def sandbox_backend(settings: Settings, stack: ExitStack, notify: Notify | None = None) -> BackendSetup:
    """Local files or the configured sandbox (which connects lazily)."""
    return make_backend(settings.sandbox, settings.paths.workspace, settings.paths.data, stack,
                        notify or _quiet)


@dataclass
class Resources:
    settings: Settings
    checkpointer: object
    sandbox: BackendSetup
    skill_store: VersionedStore
    agent_store: VersionedStore
    memory: object = None                    # one Mem0, or None when memory is off
    documents: DocumentIndex | None = None   # None when RAG is off
    outputs: OutputStore | None = None       # files the agent delivered (data/outputs)
    runs: RunStore | None = None             # each chat turn as a run (data/runs.sqlite)
    attachments: AttachmentStore | None = None  # records of the files attached to chats (data/attachments)
    pipelines: VersionedStore | None = None  # the users' pipeline definitions (data/pipelines.sqlite)
    pipeline_runs: PipelineRunStore | None = None  # pipeline executions (data/pipeline_runs.sqlite)
    decider: object = None                   # the decision model (logged to data/decisions.sqlite), or None when off
    stack: ExitStack = field(default_factory=ExitStack, repr=False)

    @classmethod
    def open(cls, settings: Settings, notify: Notify | None = None,
             warn: Notify | None = None) -> "Resources":
        """Open everything once. ``notify`` gets notes for the user (e.g. the sandbox
        connecting); ``warn`` gets warnings (embedding retries). Both default to silence."""
        stack = ExitStack()
        try:
            data = settings.paths.data
            checkpointer = stack.enter_context(SqliteSaver.from_conn_string(str(settings.paths.checkpoints)))
            sandbox = sandbox_backend(settings, stack, notify)
            skill_store = VersionedStore(data / "skills.sqlite")
            stack.callback(skill_store.close)
            agent_store = VersionedStore(data / "agents.sqlite", AGENT_TABLES)
            stack.callback(agent_store.close)
            runs = RunStore(data / "runs.sqlite")
            stack.callback(runs.close)
            pipelines = VersionedStore(data / "pipelines.sqlite", PIPELINE_TABLES)
            stack.callback(pipelines.close)
            pipeline_runs = PipelineRunStore(data / "pipeline_runs.sqlite")
            stack.callback(pipeline_runs.close)
            decider = make_decider(settings, warn)
            problem = decider_problem(settings)
            if problem and settings.decider.enabled and warn:
                warn(problem)
            if decider is not None:
                try:
                    decision_log = DecisionLog(data / "decisions.sqlite", redact=redact)
                except (sqlite3.Error, OSError) as error:  # the decider is still usable without its log
                    if warn:
                        warn(f"The decision log could not be opened ({type(error).__name__}): decisions are "
                             "not logged in this session.")
                else:
                    stack.callback(decision_log.close)
                    decider = LoggedDecisionModel(decider, decision_log, notify=warn)
            if settings.memory.enabled and settings.memory_key_problem():
                raise SettingsError(settings.memory_key_problem())
            embedder = None  # one for memory and documents: a local model is loaded once
            if settings.memory.enabled or settings.rag_enabled:
                embedder = embeddings(settings, warn)
                stack.callback(embedder.close)
                embedder.start()
            memory = None
            if settings.memory.enabled:
                memory = make_memory(data, settings.memory, settings.embeddings, embedder)
                stack.callback(close_memory, memory)
                memory.warn = warn or _quiet  # each user's MemoryService warns through it
            documents = None
            if settings.rag_enabled:
                documents = DocumentIndex(data, embedder)
                stack.callback(documents.close)
        except BaseException:
            stack.close()
            raise
        return cls(settings, checkpointer, sandbox, skill_store, agent_store, memory, documents,
                   OutputStore(settings.paths.data / "outputs"), runs,
                   AttachmentStore(settings.paths.data / "attachments"), pipelines, pipeline_runs,
                   decider=decider, stack=stack)

    def close(self) -> None:
        self.stack.close()

    def __enter__(self) -> "Resources":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
