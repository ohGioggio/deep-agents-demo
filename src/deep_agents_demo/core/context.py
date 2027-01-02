"""How full a chat's context is, and when it is summarized: the numbers behind /context.

Read from the saved chat only; no model call. The total is the provider's own count for the last
answer; how it splits into parts is an estimate."""
from dataclasses import dataclass

from deepagents.middleware.summarization import compute_summarization_defaults
from langchain_core.messages import AIMessage
from langchain_core.messages.utils import count_tokens_approximately

from deep_agents_demo.core.messages import has_image, without_images


@dataclass(frozen=True)
class ContextLimits:
    window: int | None  # tokens the model can read at once, None when unknown
    source: str         # where that number comes from
    starts: int         # a summary is made from this many tokens
    keeps: str          # what it leaves word for word


@dataclass(frozen=True)
class ContextUse:
    tokens: int               # what the next message starts from
    counted: bool             # the provider's count; else an estimate of the messages alone
    text: int                 # the messages' share of ``tokens``, estimated
    messages: int             # messages and tool results the model still gets word for word
    images: int = 0           # messages with images among them
    images_sent: int = 0
    summarized: int = 0       # messages the last summary replaced
    history: str | None = None  # the agent's file with their full text


def context_limits(model, source: str = "") -> ContextLimits:
    """The limits Deep Agents works with for ``model``: the same rule that starts a summary."""
    window = (model.profile or {}).get("max_input_tokens")
    rule = compute_summarization_defaults(model)
    (kind, start), (kept_kind, kept) = rule["trigger"], rule["keep"]
    return ContextLimits(window, source or ("the model's known size" if window else ""),
                         int(window * start) if kind == "fraction" and window else int(start),
                         f"the newest {kept:.0%} of the window" if kept_kind == "fraction"
                         else f"the newest {kept} {kept_kind}")


def _cutoff(messages, event) -> int:
    """Where the messages after the summary start; the id stays right when earlier ones were removed."""
    wanted = event.get("cutoff_message_id")
    if wanted is not None:
        for index, message in enumerate(messages):
            if message.id == wanted:
                return index
    return min(event.get("cutoff_index") or 0, len(messages))


def context_use(state: dict, keep_images: int) -> ContextUse:
    """``state``: the chat's saved values. ``keep_images``: how many messages' images are still sent."""
    messages = state.get("messages", [])
    event = state.get("_summarization_event")
    start = _cutoff(messages, event) if event else 0
    kept = messages[start:]
    # A count from before the summary says how full the chat was then.
    fresh = max(start, event.get("created_at_index") or 0) if event else 0
    last = next((i for i in range(len(messages) - 1, fresh - 1, -1)
                 if isinstance(messages[i], AIMessage) and (messages[i].usage_metadata or {}).get("total_tokens")),
                None)

    def estimate(part) -> int:
        return count_tokens_approximately([without_images(m, "") if has_image(m) else m for m in part])

    text = estimate([*([event["summary_message"]] if event else []), *kept])
    total = text if last is None else messages[last].usage_metadata["total_tokens"] + estimate(messages[last + 1:])
    images = sum(has_image(m) for m in kept)
    return ContextUse(total, last is not None, min(text, total), len(kept), images, min(images, keep_images),
                      start, event.get("file_path") if event else None)
