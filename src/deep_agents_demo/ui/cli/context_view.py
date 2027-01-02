"""What /context prints."""
from deep_agents_demo.core.context import ContextLimits, ContextUse

WIDTH = 24


def _bar(tokens: int, window: int, blocks: bool) -> str:
    full = min(WIDTH, round(WIDTH * tokens / window))
    return ("█" if blocks else "#") * full + ("░" if blocks else "-") * (WIDTH - full)


def format_context(chat: str, use: ContextUse | None, limits: ContextLimits, blocks: bool = False) -> str:
    """``use`` is None for a chat with no messages. ``blocks``: the terminal can show block characters."""
    window = limits.window
    lines = []
    if use is None:
        lines.append(f"Context of {chat}: empty, no messages yet")
    else:
        about = "" if use.counted else "about "
        lines.append(f"Context of {chat}: {about}{use.tokens:,} "
                     + (f"of {window:,} tokens ({use.tokens / window:.0%})" if window else "tokens"))
        if window:
            lines.append("  " + _bar(use.tokens, window, blocks))
        sent = f"{use.images_sent} of {use.images} messages with images are still sent" if use.images else ""
        rows = [("Messages", f"{use.text:,}", f"{use.messages} messages and tool results (estimate)")]
        if use.counted:
            rows.append(("Instructions, tools, images", f"{use.tokens - use.text:,}", sent))
        else:
            rows.append(("Instructions, tools, images", "?", "the provider didn't count the last answer"))
        wide = max(len(row[1]) for row in rows)
        lines += ["", *(f"  {name:<27}  {count:>{wide}}  {note}".rstrip() for name, count, note in rows)]
    lines += ["", f"  Window   {window:,} tokens, from {limits.source}" if window else
              "  Window   unknown: the provider doesn't say. Set MODEL_CONTEXT_WINDOW in .env",
              f"  Summary  starts at {limits.starts:,} tokens, keeps {limits.keeps}"]
    if use is None or not use.summarized:
        lines.append("  So far   no summary yet")
    else:
        lines.append(f"  So far   the first {use.summarized} messages are summarized"
                     + (f"; the agent keeps their full text in {use.history}" if use.history else ""))
    return "\n".join(lines)
