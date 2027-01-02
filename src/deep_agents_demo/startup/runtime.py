"""Composition root, per user: the agent and everything a chat session needs.

Everything else receives what it needs as arguments. To see how the demo is
wired (which model, memory, documents and sandbox an agent gets), read this
module and ``resources.py`` (what is shared by every user); to change the wiring,
change it here. A new feature is one more line in ``features()``.
"""
import functools
import threading
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

from deepagents.backends import FilesystemBackend
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import SecretStr
from urllib.parse import urlsplit

from deep_agents_demo.config import Settings
from deep_agents_demo.core.assembly import build_agent, worker_factory
from deep_agents_demo.core.context import ContextLimits, context_limits
from deep_agents_demo.core.tools import ToolRegistry, tool_name
from deep_agents_demo.features.agents.builtins import BUILTIN_AGENTS
from deep_agents_demo.features.agents.manager import AgentManager
from deep_agents_demo.features.agents.registry import AgentRegistry
from deep_agents_demo.features.attachments.feature import attachments_feature
from deep_agents_demo.features.attachments.service import Attachments
from deep_agents_demo.features.catalog.feature import catalog_feature
from deep_agents_demo.features.documents.feature import documents_feature
from deep_agents_demo.features.files.feature import deliver_file, files_feature
from deep_agents_demo.features.guardrails.feature import Guardrails
from deep_agents_demo.features.images.feature import images_feature
from deep_agents_demo.features.images.uploads import Uploads
from deep_agents_demo.features.memory.feature import file_memory_feature, memory_feature
from deep_agents_demo.features.memory.service import (
    MemoryService,
)
from deep_agents_demo.features.memory.updates import MemoryDecider
from deep_agents_demo.features.orchestration.feature import orchestration_feature
from deep_agents_demo.features.pipelines.designer import INTERNAL_AGENTS
from deep_agents_demo.features.pipelines.feature import pipelines_feature
from deep_agents_demo.features.pipelines.folder import folder_for
from deep_agents_demo.features.pipelines.ops import CATALOG, OpContext, capabilities
from deep_agents_demo.features.pipelines.runner import PipelineRunner
from deep_agents_demo.features.pipelines.service import PipelineService
from deep_agents_demo.features.sandbox.chat_files import CHAT_FILES, ChatFolders, local_chat_folder
from deep_agents_demo.features.sandbox.feature import chat_folder_feature
from deep_agents_demo.features.sandbox.scope import ChatScope, chat_folder, user_folder
from deep_agents_demo.features.skills.manager import SkillManager
from deep_agents_demo.persistence.chats import Chats, thread_id
from deep_agents_demo.persistence.attachments import AttachmentStore
from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore
from deep_agents_demo.persistence.runs import RunStore
from deep_agents_demo.providers.chat import chat_model, memory_chat_model
from deep_agents_demo.providers.context_window import context_window, with_window
from deep_agents_demo.startup.resources import Resources


def _quiet(*_args, **_kwargs) -> None:
    return None


@dataclass
class Runtime:
    """Everything a chat session needs, all closed by the ExitStack it was built with."""
    agent: Any
    chats: Chats
    preview: Callable | None = None  # describes a paused tool call for the approval prompt
    uploads: Uploads | None = None  # saves images the user attaches
    agents: AgentRegistry | None = None   # the AgentRegistry the agent was built from
    agent_manager: AgentManager | None = None  # the user's agents; set ``changed`` after an approved change
    rebuild: Callable[[], tuple] | None = None  # () -> (agent, AgentRegistry, make_worker), with the same settings
    say: Callable[[str], None] = _quiet    # notes for the user outside a turn
    make_worker: Callable | None = None  # (name, extra_middleware, backend=None) -> a standalone agent, for plan runners
    outputs: OutputStore | None = None  # the OutputStore: files the agent delivered, for front ends to list
    backend_for: Callable | None = None  # (ChatScope) -> this user's backend working for that scope, e.g. a pinned one
    scope: ChatScope | None = None    # the ChatScope: the current user and chat, which the backend reads on each call
    folders: ChatFolders | None = None  # the ChatFolders: moves or removes a chat's folders on rename and delete
    attachments_store: AttachmentStore | None = None  # the AttachmentStore: records of the files attached to chats
    attachments: Attachments | None = None  # the Attachments service: attaches a file to the current chat
    pipelines: PipelineService | None = None  # the PipelineService: this user's pipelines
    pipeline_runs: PipelineRunStore | None = None  # the PipelineRunStore: executions of pipelines, for /pipeline runs and trace
    pipeline_runner: Callable | None = None  # (sink) -> a PipelineRunner bound to the current chat when called
    lookup_tools: frozenset = frozenset()  # the enabled lookup tools (swarm workers may use them too)
    limits: ContextLimits | None = None  # how much the chat model can read, and when a chat is summarized
    lock: Any = field(default_factory=threading.RLock, repr=False, compare=False)  # one rebuild at a time
    rebuild_failed: bool = field(default=False, repr=False, compare=False)  # the last rebuild raised
    last_rebuild_error: str | None = field(default=None, repr=False, compare=False)  # its text, last warned

    def refresh(self, retry: bool = False) -> bool:
        """After an approved agent change, rebuild: a new agent is usable at once (task, rooms,
        plans, swarms), a changed one from the next message. Parallel callers rebuild once.

        A rebuild that raised is not repeated by the calls inside the same message (a ``task``
        waiting for its agent polls this): it waits for a new approved change, or for ``retry``
        (the REPL asks after each message)."""
        with self.lock:
            if self.agent_manager is None or self.rebuild is None:
                return False
            if not (self.agent_manager.changed or (retry and self.rebuild_failed)):
                return False
            # Cleared before the definitions are read, so an agent saved while this rebuild
            # runs stays pending for the next refresh.
            self.agent_manager.changed = False
            try:
                self.agent, self.agents, self.make_worker = self.rebuild()
            except Exception as error:  # keep chatting with the agents that worked
                self.rebuild_failed = True  # held until a new change or the next message
                text = str(error)
                if text != self.last_rebuild_error:  # the same error again is not said again
                    self.say(f"Couldn't rebuild the agents ({error}); the previous ones stay in use. "
                             "It will be tried again after your next message.")
                self.last_rebuild_error = text
                return False
            except BaseException:  # stopped half-way: still to be done
                self.agent_manager.changed = True
                raise
            self.chats.agent = self.agent
            self.rebuild_failed = False
            self.last_rebuild_error = None
            return True


def newest_worker_factory(runtime):
    """The worker factory of the newest agents: a waiting agent change is rebuilt in first, so a
    ``task``, plan, room or swarm can use an agent approved earlier in this message. None when
    the runtime has no workers. The one path to the newest workers (``task`` and the chat's runners)."""
    refresh = getattr(runtime, "refresh", None)
    if refresh is not None:
        refresh()
    return runtime.make_worker


def skill_manager(resources: Resources, user: str, say=None) -> SkillManager:
    manager = SkillManager(resources.skill_store, user, resources.settings.paths.workspace, say)
    manager.sync_folder()  # the database is the source of truth
    return manager


def agent_manager(resources: Resources, user: str) -> AgentManager:
    return AgentManager(resources.agent_store, user, frozenset())  # known tools are set once features exist


def user_backend(setup, user: str, scope=None):
    """The agent's backend with local files limited to the shared folders and this user's own,
    working for ``scope`` (the user's current chat)."""
    return setup.for_user(user, scope) if setup.for_user is not None else setup.backend


def working_folder(settings, setup, scope):
    """``folder()`` for the prompt line naming the chat's working folder, or None when the
    agent works somewhere shared (a sandbox without per-chat isolation)."""
    if settings.sandbox.provider == "none":
        return lambda: f"{CHAT_FILES}/"
    if settings.sandbox.provider == "openshell" and settings.sandbox.isolation == "chat":
        return lambda: scope.folder(setup.workdir)
    return None


def attachments_service(resources: Resources, user: str, scope) -> Attachments:
    """Attaches files to this user's current chat, where the chat's files live: its sandbox
    folder, the shared sandbox folder, or its local folder (no sandbox).

    Each attach works through ``backend_for(scope_copy)``: this user's backend bound to a copy of
    the chat scope (the same sandbox connection), so a ``/switch`` meanwhile can't move the files."""
    settings, setup = resources.settings, resources.sandbox
    workspace = settings.paths.workspace
    local = settings.sandbox.provider == "none"
    isolated = not local and settings.sandbox.provider == "openshell" and settings.sandbox.isolation == "chat"
    mode = "local" if local else "sandbox" if isolated else "shared"
    base = {"local": lambda chat: CHAT_FILES,
            "sandbox": lambda chat: chat_folder(setup.workdir, user, chat),  # type: ignore[arg-type]  # a sandbox has one
            "shared": lambda chat: setup.workdir}[mode]
    return Attachments(lambda chat: user_backend(setup, user, ChatScope(user, chat)), resources.attachments,
                       settings.attach, user, scope, mode, base=base,
                       local_folder=lambda chat: local_chat_folder(workspace, user, chat),
                       user_part=user_folder(user) if mode == "shared" else None)


def chat_folders(settings, setup, user: str) -> ChatFolders:
    """Moves and removes a chat's folders: in the sandbox only when chats are isolated there
    (``setup`` may be None without one)."""
    sandboxed = settings.sandbox.provider == "openshell" and settings.sandbox.isolation == "chat"
    lazy = setup.backend.default if sandboxed else None
    return ChatFolders(user, setup.workdir if setup is not None else None, lazy.maintenance_execute if lazy is not None else None,
                       settings.paths.workspace, lazy.forget_folder if lazy is not None else None)


def features(resources: Resources, user: str, skills=None, guardrails=None, agents=None, scope=None,
             attachments=None, pipelines=None, say=None):
    """The features this configuration turns on, in prompt order."""
    settings, setup = resources.settings, resources.sandbox
    yield catalog_feature()  # example tools, always available
    nvidia = (urlsplit(settings.chat.base_url or "").hostname or "").endswith(".nvidia.com")
    yield images_feature(setup.skills_prefix, say, "NVIDIA" if nvidia else "The provider")  # attached images; check rendered ones
    files = files_feature(user_backend(setup, user, scope),
                          resources.outputs,  # type: ignore[arg-type]  # Resources.open sets it
                          user, settings.file_output,
                          chat_of=lambda: scope.chat if scope is not None else None)
    if files is not None:
        yield files  # documents and data delivered as versioned files
    if skills is not None:
        yield skills.feature()
    if agents is not None:
        yield agents.feature()
    yield orchestration_feature()  # run_plan: subagent-driven execution with review
    if resources.memory is not None:
        decider = MemoryDecider(memory_chat_model(settings))  # how a new fact changes memories
        # this user's id, on the shared store
        service = MemoryService(resources.memory, user, decider=decider)
        if guardrails is not None:
            guardrails.describe_memory = service.describe  # show what `forget` would remove
        yield memory_feature(service, settings.memory.recall_mode)
    else:
        yield file_memory_feature(setup.skills_prefix)
    if resources.documents is not None:
        yield documents_feature(resources.documents)
    if setup.feature is not None:
        yield setup.feature  # how to work in the sandbox
    folder = working_folder(settings, setup, scope) if scope is not None else None
    if folder is not None:
        yield chat_folder_feature(folder)  # names the chat's folder on every model call
    if attachments is not None:
        yield attachments_feature(attachments)  # attached files: how to read them, list_attachments
    if pipelines is not None:
        yield pipelines_feature(pipelines)  # the pipeline-designer's own tools
    if guardrails is not None:
        yield guardrails.feature()  # risky actions pause for the user


def build_runtime(resources: Resources, user: str, notify=None, chat: str = "default") -> Runtime:
    """The full agent for one user, on the process's shared ``resources``. ``notify``
    gets notes for the user (warnings about tools and agents); default: silence.
    ``chat`` is the chat the session starts in: it is the one ``ChatScope`` every agent and
    worker of this runtime works for, and the front end updates it when the chat changes."""
    say = notify or _quiet
    settings, saver, setup = resources.settings, resources.checkpointer, resources.sandbox
    scope = ChatScope(user, chat)
    backend = user_backend(setup, user, scope)
    skills = skill_manager(resources, user, say)
    my_agents = agent_manager(resources, user)
    guardrails = Guardrails()
    attachments = attachments_service(resources, user, scope)
    pipelines = PipelineService(resources.pipelines,  # type: ignore[arg-type]  # Resources.open sets it
                               user,
                               capabilities=capabilities(settings, decider=resources.decider is not None))
    enabled = list(features(resources, user, skills, guardrails, my_agents, scope, attachments, pipelines,
                            say=say))
    registry = ToolRegistry(enabled)
    for problem in registry.problems(settings.disabled_tools):
        say(f"Warning: {problem}")
    skills.known_tools = registry.names()  # a skill may only declare tools that exist
    my_agents.known_tools = registry.names()  # so may an agent

    def load_agents():
        # Folders (AGENT_DIRS, then the workspace's agents/), then installed, then the
        # user's own: a later source wins on a name clash.
        installed, own, notes = my_agents.definitions()
        # The demo's researcher exists only when some feature has lookups.
        replaceable = ("general-purpose", "researcher") if any(f.lookups for f in enabled) \
            else ("general-purpose",)
        agents = AgentRegistry.load([*settings.agent_dirs, settings.paths.workspace / "agents"],
                                    registry.names(), installed=installed, own=own,
                                    replaceable=replaceable)
        agents.warnings += notes
        my_agents.registry = agents
        return agents

    runtime = None  # set below; a ``task`` for an agent made in this message refreshes it

    def newest_workers():
        return newest_worker_factory(runtime)

    def make_agent():
        agents = load_agents()
        shared = dict(skills_prefix=setup.skills_prefix, disabled_tools=settings.disabled_tools,
                      agents=agents.agents(), model_for=lambda name: sized_model(settings, name),
                      max_calls=settings.subagent_max_calls)
        agent = build_agent(sized_model(settings), saver, backend, enabled,
                            max_parallel=settings.subagent_max_parallel,
                            newest_workers=newest_workers,
                            newest_settled=my_agents.settled.get,
                            internal=tuple(INTERNAL_AGENTS.values()), **shared)
        # Plan workers and reviewers: the same agents and limits, run by the chat loop.
        make = worker_factory(sized_model(settings), saver, backend, enabled,
                              builtins=tuple(BUILTIN_AGENTS.values()),
                              internal=tuple(INTERNAL_AGENTS.values()), **shared)
        return agent, agents, make

    agent, agents, make = make_agent()
    for warning in agents.warnings:
        say(f"Agents: {warning}")

    skills.needs_approval = my_agents.needs_approval = True  # the preview below records approvals
    def preview(name, args):
        return skills.plan(name, args) or my_agents.plan(name, args) or guardrails.preview(name, args)

    runtime = Runtime(agent=agent, chats=Chats(saver, agent, user, outputs=resources.outputs, runs=resources.runs,
                                               attachments=resources.attachments,
                                               stores=(resources.pipeline_runs,)),
                      preview=preview,
                      uploads=Uploads(settings.paths.workspace, user, setup.skills_prefix),
                      agents=agents, agent_manager=my_agents, rebuild=make_agent, say=say,
                      make_worker=make, outputs=resources.outputs, scope=scope,
                      backend_for=lambda s: user_backend(setup, user, s),
                      attachments_store=resources.attachments, attachments=attachments,
                      folders=chat_folders(settings, setup, user),
                      lookup_tools=frozenset(tool_name(tool) for f in enabled for tool in f.lookups)
                      - frozenset(settings.disabled_tools))
    runtime.limits = context_limits(sized_model(settings), context_window(settings)[1])
    runtime.pipelines = pipelines
    runtime.pipeline_runs = resources.pipeline_runs
    runtime.pipeline_runner = lambda sink: pipeline_runner(resources, runtime, user, sink)
    my_agents.refresh = runtime.refresh  # list_agents shows an agent approved in this message
    return runtime


def sized_model(settings: Settings, name: str | None = None) -> ChatOpenAI:
    """A chat model for an agent: one that knows when its chat gets too long."""
    return with_window(chat_model(settings, name), settings, name)


def pipeline_runner(resources: Resources, runtime: Runtime, user: str, sink) -> PipelineRunner:
    """A runner for the chat the user is in right now: it stays in that chat even after a /switch."""
    settings = resources.settings
    assert runtime.scope is not None  # build_runtime sets it
    pinned = runtime.scope.pinned()
    model = chat_model(settings)

    def context(run_id: str, node_id: str) -> OpContext:
        return OpContext(run_id, node_id, model=model, folder=folder_for(runtime.attachments, pinned),
                         deliver=functools.partial(
                             deliver_file, resources.outputs,  # type: ignore[arg-type]  # Resources.open sets it
                             user, pinned.chat),
                         attachments=runtime.attachments, chat=pinned.chat, decider=resources.decider)

    return PipelineRunner(store=resources.pipeline_runs, catalog=CATALOG, checkpointer=resources.checkpointer,
                          context=context, chat_thread=thread_id(user, pinned.chat), user=user,
                          chat=pinned.chat, sink=sink,
                          capabilities=capabilities(settings, decider=resources.decider is not None))


def history_runtime(settings: Settings, user: str, stack: ExitStack) -> Runtime:
    """Enough of the agent to read and manage saved chats; its model is never called."""
    settings.paths.data.mkdir(parents=True, exist_ok=True)  # a fresh checkout has no data dir yet
    saver = stack.enter_context(SqliteSaver.from_conn_string(str(settings.paths.checkpoints)))
    agent = build_agent(ChatOpenAI(model="unused", api_key=SecretStr("unused")), saver,
                        FilesystemBackend(root_dir=str(settings.paths.workspace), virtual_mode=True))
    outputs = OutputStore(settings.paths.data / "outputs")
    runs = RunStore(settings.paths.data / "runs.sqlite")
    stack.callback(runs.close)
    attachments = AttachmentStore(settings.paths.data / "attachments")
    pipeline_runs = PipelineRunStore(settings.paths.data / "pipeline_runs.sqlite")  # so a delete clears them too
    stack.callback(pipeline_runs.close)
    return Runtime(agent=agent, chats=Chats(saver, agent, user, outputs=outputs, runs=runs, attachments=attachments,
                                            stores=(pipeline_runs,)),
                   outputs=outputs, attachments_store=attachments)
