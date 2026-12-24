"""Project paths and typed settings.

Settings are read from the environment once, by ``Settings.from_env()``, and
passed to whatever needs them. No other module reads environment variables, so
every dependency on configuration is visible in a function signature, and
tests build a ``Settings`` instead of patching ``os.environ``.
"""
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

# The package is installed in editable mode from src/, so the project root is
# two levels above this package. .env, data/ and demo_workspace/ live there,
# which keeps the demo working when launched from any directory.
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WORKSPACE = ROOT / "demo_workspace"
CHECKPOINTS = ROOT / "demo_checkpoints.sqlite"
ENV_FILE = ROOT / ".env"

RECALL_MODES = ("tool", "auto", "both")
EMBEDDING_PROVIDERS = ("auto", "nvidia", "openai")
TRUE_WORDS = ("true", "1", "yes", "on")
FALSE_WORDS = ("false", "0", "no", "off")
ROOM_FORMATS = ("moderated", "roundrobin", "debate", "redteam")
FILE_OUTPUT_MODES = ("auto", "always", "never")
SANDBOX_PROVIDERS = ("none", "daytona", "openshell")
SANDBOX_ISOLATIONS = ("chat", "none")
# The decision-model dialects (kept equal to providers.decisions.DECIDERS.names() by a test, so
# this module never imports the provider).
DECIDER_PROVIDERS = ("decisions",)
DEFAULT_CHAT_URL = "https://api.openai.com/v1"  # where the chat goes when OPENAI_BASE_URL is blank
DEFAULT_EMBEDDING_URL = "https://api.openai.com/v1"
PLACEHOLDERS = {"your-api-key", "your-model-id"}


class SettingsError(ValueError):
    """A wrong or missing setting or key, in words for the user: a one-shot command shows it as one
    line, without a traceback (ui/cli/errors.py)."""


def origin(url: str | None) -> tuple[str, bytes, int] | None:
    """(scheme, host, port) of an http or https URL, default port filled in; None for anything else.

    The openai clients (chat, embeddings, memory) send with httpx2, the decision model with httpx; both
    read a URL the same way, so this is the host a request really goes to."""
    import httpx  # here: it is slow to import, and the input box is shown before it is needed

    try:
        parts = httpx.URL(url or "")
        if parts.scheme not in ("http", "https") or not parts.raw_host:
            return None
        return parts.scheme, parts.raw_host.lower(), parts.port or (443 if parts.scheme == "https" else 80)
    except (httpx.InvalidURL, ValueError):  # a bad port or host
        return None


def same_origin(url: str | None, chat_url: str | None) -> bool:
    """Whether a request to ``url`` goes where the chat's requests go, so the chat key may go too.
    A blank ``chat_url`` is api.openai.com; the very same text is the same place."""
    url, chat_url = url or DEFAULT_CHAT_URL, chat_url or DEFAULT_CHAT_URL
    if url == chat_url:
        return True
    try:
        if urlsplit(url).hostname != urlsplit(chat_url).hostname:
            return False  # plainly elsewhere (this only ever refuses)
    except ValueError:
        return False
    found = origin(url)
    return found is not None and found == origin(chat_url)


_DECIDER_PATH = re.compile(r"/[A-Za-z0-9._~/-]*")


def decider_path(path: str | None) -> str | None:
    """A DECIDER_PATH that can only be a path under DECIDER_BASE_URL, or a settings error.

    The path is joined to the base URL after the origin check that lets the chat key be reused, so
    anything that could name another host or port (no leading slash, ``@``, ``:``, ``//``, ``..``) is refused."""
    if path is None:
        return None
    if not _DECIDER_PATH.fullmatch(path) or "//" in path or ".." in path.split("/"):
        raise SettingsError("DECIDER_PATH must be a path such as /decisions: it starts with / and holds only "
                         "letters, digits, . _ ~ - and /, so it cannot point to another host")
    return path


@dataclass(frozen=True)
class ChatSettings:
    api_key: str | None = field(repr=False)
    model: str | None
    base_url: str | None

    def problem(self) -> str | None:
        """Why a chat model can't be used, or None if it can."""
        if not self.api_key or not self.model or {self.api_key, self.model} & PLACEHOLDERS:
            return ("Fill in OPENAI_API_KEY and AGENT_MODEL in .env in the project root "
                    "(or set them in your environment).")
        return None


@dataclass(frozen=True)
class EmbeddingSettings:
    model: str = "text-embedding-3-small"
    api_key: str | None = field(default=None, repr=False)
    base_url: str = DEFAULT_EMBEDDING_URL
    provider: str = "auto"
    dimensions: int = 1536
    batch_size: int = 16


@dataclass(frozen=True)
class MemorySettings:
    enabled: bool = True
    recall_mode: str = "auto"
    # Mem0's extraction model; from_env fills blanks from the chat settings.
    model: str | None = None
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None


@dataclass(frozen=True)
class SandboxSettings:
    provider: str = "none"
    daytona_api_key: str | None = field(default=None, repr=False)
    daytona_sandbox_id: str | None = None
    openshell_name: str = "deep-agents-demo"
    openshell_workspace: str = "default"
    openshell_workdir: str = "/sandbox"
    isolation: str = "chat"  # "chat": one jailed folder per chat; "none": one shared folder


@dataclass(frozen=True)
class AttachSettings:
    max_mb: int = 50              # largest attached file
    markdown_max_mb: int = 5      # largest attached file kept as Markdown text
    convert_timeout: int = 300    # seconds one conversion may take


@dataclass(frozen=True)
class DeciderSettings:
    """The decision model (probabilities for yes/no, choice and score questions); off by default."""
    enabled: bool = False
    provider: str = "decisions"
    model: str = "perplexity-ai/pplx-decider-v1.3"
    base_url: str = "https://integrate.api.nvidia.com/v1"
    api_key: str | None = field(default=None, repr=False)
    path: str | None = None          # blank: the dialect's own path
    auth_header: str | None = None   # blank: Authorization: Bearer
    envelope: str | None = None      # blank: the body is sent as is; a name wraps it as {name: body}
    timeout: float = 10              # seconds one request may take


@dataclass(frozen=True)
class Paths:
    data: Path = DATA
    workspace: Path = WORKSPACE
    checkpoints: Path = CHECKPOINTS


@dataclass(frozen=True)
class Settings:
    chat: ChatSettings
    embeddings: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    sandbox: SandboxSettings = field(default_factory=SandboxSettings)
    decider: DeciderSettings = field(default_factory=DeciderSettings)
    rag_enabled: bool = True
    requests_per_minute: float = 0.0  # 0 = no cap
    request_timeout: float = 120.0    # seconds a chat request may take before it is retried
    disabled_tools: tuple = ()        # tool names hidden from the agent and refused
    agent_dirs: tuple = ()            # extra folders of agent files (before demo_workspace/agents)
    subagent_max_calls: int = 25      # model calls per subagent run
    plan_max_attempts: int = 2        # reviews a plan step may fail before the user is asked
    orchestration_max_calls: int = 150  # model calls one plan (or room) may use before asking
    subagent_max_parallel: int = 3    # subagents running at the same time
    swarm_max_tasks: int = 8          # tasks one swarm may run (at least 2)
    swarm_max_parallel: int = 3       # swarm workers running at the same time
    room_max_turns: int = 12          # participant turns in a moderated room
    room_recent_turns: int = 3        # turns a room's participants see verbatim (the rest is minutes)
    room_opening_round: bool = True   # each participant answers alone before the moderator's first call
    room_format: str = "moderated"    # the default room format (ROOM_FORMATS)
    file_output: str = "auto"         # FILE_OUTPUT: deliver documents as files (auto, always, never)
    attach: AttachSettings = field(default_factory=AttachSettings)
    paths: Paths = field(default_factory=Paths)

    def embedding_key_problem(self) -> str | None:
        """Why the embeddings have no key although the chat has one, or None."""
        if self.embeddings.api_key or not self.chat.api_key \
                or same_origin(self.embeddings.base_url, self.chat.base_url):
            return None
        return ("Set EMBEDDING_API_KEY: OPENAI_API_KEY is reused only when EMBEDDING_BASE_URL (blank: "
                "api.openai.com) has the same scheme, host and port as OPENAI_BASE_URL (or OPENAI_API_BASE). Or turn off "
                "MEMORY_ENABLED and RAG_ENABLED.")

    def memory_key_problem(self) -> str | None:
        """Why the memory model has no key although the chat has one, or None."""
        if self.memory.api_key or not self.chat.api_key \
                or same_origin(self.memory.base_url or self.chat.base_url, self.chat.base_url):
            return None
        return ("Set MEMORY_API_KEY: OPENAI_API_KEY is reused only when MEMORY_BASE_URL has the same scheme, "
                "host and port as OPENAI_BASE_URL (or OPENAI_API_BASE). Or set MEMORY_ENABLED=false.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        """Read and validate every setting. Raises SettingsError with a readable message."""

        def get(name, default=None):
            return (env.get(name) or "").strip() or default

        def flag(name, default="true"):
            raw = get(name, default)
            if raw.lower() not in TRUE_WORDS + FALSE_WORDS:
                raise SettingsError(f"{name} must be true or false (also 1/0, yes/no, on/off), not {raw!r}")
            return raw.lower() in TRUE_WORDS

        def number(name, default, kind=int):
            raw = get(name, str(default))
            try:
                return kind(raw)
            except ValueError:
                raise SettingsError(f"{name} must be a number, not {raw!r}") from None

        # OPENAI_API_BASE too, in the chat client's own order: every key rule compares with where chat goes.
        chat = ChatSettings(api_key=get("OPENAI_API_KEY"), model=get("AGENT_MODEL"),
                            base_url=get("OPENAI_BASE_URL") or get("OPENAI_API_BASE"))
        recall_mode = get("MEMORY_RECALL", "auto").lower()
        if recall_mode not in RECALL_MODES:
            raise SettingsError(f"MEMORY_RECALL must be one of: {', '.join(RECALL_MODES)}")
        room_format = get("ROOM_FORMAT", "moderated").lower()
        if room_format not in ROOM_FORMATS:
            raise SettingsError(f"ROOM_FORMAT must be one of: {', '.join(ROOM_FORMATS)}")
        file_output = get("FILE_OUTPUT", "auto").lower()
        if file_output not in FILE_OUTPUT_MODES:
            raise SettingsError(f"FILE_OUTPUT must be one of: {', '.join(FILE_OUTPUT_MODES)}")
        provider = get("SANDBOX_PROVIDER", "none").lower()
        if provider not in SANDBOX_PROVIDERS:
            raise SettingsError(f"SANDBOX_PROVIDER must be one of: {', '.join(SANDBOX_PROVIDERS)}")
        if provider == "daytona" and not get("DAYTONA_API_KEY"):
            raise SettingsError("Set DAYTONA_API_KEY to enable sandbox execution")
        isolation = get("SANDBOX_ISOLATION", "chat").lower()
        if isolation not in SANDBOX_ISOLATIONS:
            raise SettingsError(f"SANDBOX_ISOLATION must be one of: {', '.join(SANDBOX_ISOLATIONS)}")
        if provider == "daytona" and isolation == "chat":
            raise SettingsError("Daytona can't isolate chats yet. Set SANDBOX_ISOLATION=none to use it shared.")
        batch_size = number("EMBEDDING_BATCH_SIZE", 16)
        if batch_size < 1:
            raise SettingsError("EMBEDDING_BATCH_SIZE must be at least 1")
        def at_least_one(name, default):
            value = number(name, default)
            if value < 1:
                raise SettingsError(f"{name} must be at least 1")
            return value

        max_calls = at_least_one("SUBAGENT_MAX_CALLS", 25)
        embedding_provider = get("EMBEDDING_PROVIDER", "auto").lower()
        if embedding_provider not in EMBEDDING_PROVIDERS:
            raise SettingsError(f"EMBEDDING_PROVIDER must be one of: {', '.join(EMBEDDING_PROVIDERS)}")
        requests_per_minute = number("API_REQUESTS_PER_MINUTE", 0, float)
        if not math.isfinite(requests_per_minute) or requests_per_minute < 0:
            raise SettingsError("API_REQUESTS_PER_MINUTE must be 0 (no cap) or a positive number")
        swarm_max_tasks = number("SWARM_MAX_TASKS", 8)
        if swarm_max_tasks < 2:
            raise SettingsError("SWARM_MAX_TASKS must be at least 2")
        # blank: the same as SUBAGENT_MAX_PARALLEL
        swarm_max_parallel = (at_least_one("SWARM_MAX_PARALLEL", 3) if get("SWARM_MAX_PARALLEL")
                              else at_least_one("SUBAGENT_MAX_PARALLEL", 3))
        try:
            agent_dirs = tuple(Path(part.strip()).expanduser()
                               for part in get("AGENT_DIRS", "").split(os.pathsep) if part.strip())
        except RuntimeError as error:  # e.g. ~someone for a user that doesn't exist
            raise SettingsError(f"AGENT_DIRS: {error}") from None
        def attach_number(name, default):
            value = number(name, default)
            if value < 1:
                raise SettingsError(f"{name} must be at least 1")
            return value

        attach = AttachSettings(max_mb=attach_number("ATTACH_MAX_MB", 50),
                                markdown_max_mb=attach_number("ATTACH_MARKDOWN_MAX_MB", 5),
                                convert_timeout=attach_number("ATTACH_CONVERT_TIMEOUT", 300))
        decider_provider = get("DECIDER_PROVIDER", "decisions").lower()
        if decider_provider not in DECIDER_PROVIDERS:
            raise SettingsError(f"DECIDER_PROVIDER must be one of: {', '.join(DECIDER_PROVIDERS)}")
        # The chat key is reused only where the chat itself sends it; elsewhere the setting stays blank.
        def chat_key_for(url):
            return chat.api_key if same_origin(url, chat.base_url) else None

        embedding_url = get("EMBEDDING_BASE_URL", DEFAULT_EMBEDDING_URL)
        memory_url = get("MEMORY_BASE_URL", chat.base_url)
        decider_url = get("DECIDER_BASE_URL", DeciderSettings.base_url)
        # The decision model asks for more: its own origin must be https.
        same_host = same_origin(decider_url, chat.base_url) and decider_url.lower().startswith("https://")
        decider = DeciderSettings(
            enabled=flag("DECIDER_ENABLED", "false"),
            provider=decider_provider,
            model=get("DECIDER_MODEL", DeciderSettings.model),
            base_url=decider_url,
            api_key=get("DECIDER_API_KEY", chat.api_key if same_host else None),
            path=decider_path(get("DECIDER_PATH")),
            auth_header=get("DECIDER_AUTH_HEADER"),
            envelope=get("DECIDER_ENVELOPE"),
            timeout=at_least_one("DECIDER_TIMEOUT", 10),
        )
        return cls(
            chat=chat,
            attach=attach,
            decider=decider,
            embeddings=EmbeddingSettings(
                model=get("EMBEDDING_MODEL", "text-embedding-3-small"),
                api_key=get("EMBEDDING_API_KEY", chat_key_for(embedding_url)),
                base_url=embedding_url,
                provider=embedding_provider,
                dimensions=at_least_one("EMBEDDING_DIMENSIONS", 1536),
                batch_size=batch_size,
            ),
            memory=MemorySettings(
                enabled=flag("MEMORY_ENABLED"),
                recall_mode=recall_mode,
                model=get("MEMORY_MODEL", chat.model),
                api_key=get("MEMORY_API_KEY", chat_key_for(memory_url)),
                base_url=memory_url,
            ),
            sandbox=SandboxSettings(
                provider=provider,
                daytona_api_key=get("DAYTONA_API_KEY"),
                daytona_sandbox_id=get("DAYTONA_SANDBOX_ID"),
                openshell_name=get("OPENSHELL_SANDBOX_NAME", "deep-agents-demo"),
                openshell_workspace=get("OPENSHELL_WORKSPACE", "default"),
                openshell_workdir=get("OPENSHELL_WORKDIR", "/sandbox"),
                isolation=isolation,
            ),
            file_output=file_output,
            rag_enabled=flag("RAG_ENABLED"),
            requests_per_minute=requests_per_minute,
            request_timeout=at_least_one("API_TIMEOUT_SECONDS", 120),
            disabled_tools=tuple(dict.fromkeys(
                name for name in re.split(r"[\s,]+", get("DISABLED_TOOLS", "")) if name)),
            agent_dirs=agent_dirs,
            subagent_max_calls=max_calls,
            plan_max_attempts=at_least_one("PLAN_MAX_ATTEMPTS", 2),
            orchestration_max_calls=at_least_one("ORCHESTRATION_MAX_CALLS", 150),
            subagent_max_parallel=at_least_one("SUBAGENT_MAX_PARALLEL", 3),
            swarm_max_tasks=swarm_max_tasks,
            swarm_max_parallel=swarm_max_parallel,
            room_max_turns=at_least_one("ROOM_MAX_TURNS", 12),
            room_recent_turns=at_least_one("ROOM_RECENT_TURNS", 3),
            room_opening_round=flag("ROOM_OPENING_ROUND"),
            room_format=room_format,
        )


