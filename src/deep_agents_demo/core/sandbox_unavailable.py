"""Reading the answer a sandbox that can't be reached gives (see ``LazySandbox``)."""
import re

UNAVAILABLE = re.compile(r"Sandbox unavailable \([^\n]*?\): (.*?)\. The command did not run\.", re.DOTALL)


def unreachable_reason(output) -> str | None:
    """The first line of why the sandbox couldn't be reached, when ``output`` is LazySandbox's
    "unavailable" answer; None for any other output."""
    found = UNAVAILABLE.match((output or "").lstrip())
    if found is None:
        return None
    return next((line.strip() for line in found.group(1).splitlines() if line.strip()), "no reason given")
