"""The pipeline-designer: a built-in agent that only the /pipeline command runs.

Not in ``BUILTIN_AGENTS``: it is not in the registry, in ``task``'s list or in /agents. The composition
root passes it as ``internal=`` to ``build_agent`` and to ``worker_factory`` (so its specialist tools
resolve).
"""
from deep_agents_demo.models.agents import AgentDefinition

from .docs import llm_guide

DESIGNER_ROLE = (
    "You design pipelines for the user's /pipeline command. You get a description of what the "
    "pipeline should do (and sometimes an existing definition to change). Write the definition and "
    "call `pipeline_submit` with it; use `pipeline_catalog` to look up an op and `pipeline_get` to "
    "read a saved pipeline. You may submit at most 3 times: make each one count. The instructions below describe the format.\n\n")

# The guide asks for a reply that is only JSON; the designer hands the object to a tool instead.
_GUIDE_SWAPS = (
    ("- Reply with exactly one JSON object: no prose, no comments, no code fence.",
     "- Call `pipeline_submit` with the definition object. If it returns problems, fix them and call "
     "it again. Never paste the JSON as text. Once it answers `accepted`, stop and say so in one line."),
    ("1. The reply is one JSON object: no prose, no code fence, no comments, no trailing commas.",
     "1. The definition is one JSON object with no comments and no trailing commas; submit it with "
     "`pipeline_submit`."),
    ("The user will run `/pipeline check --from FILE.json` on your reply.",
     "`pipeline_submit` runs the same checks as `/pipeline check`."),
    ("You write a pipeline definition for the `/pipeline` command: a JSON file of typed steps.",
     "You write a pipeline definition for the `/pipeline` command: a JSON object of typed steps."),
    ("## Self-check before you answer", "## Self-check before you submit"),
    ("The pipeline name is not part of the JSON. The user gives it to `/pipeline create`.",
     "The pipeline name is not part of the JSON; the user gives it."),
)


def designer_prompt() -> str:
    guide = llm_guide()
    for old, new in _GUIDE_SWAPS:
        if old not in guide:
            raise ValueError(f"the pipeline guide no longer contains: {old}")
        guide = guide.replace(old, new)
    return DESIGNER_ROLE + guide


DESIGNER_PROMPT = designer_prompt()


INTERNAL_AGENTS = {
    "pipeline-designer": AgentDefinition(
        name="pipeline-designer", source="built-in",
        tools=("pipeline_submit", "pipeline_catalog", "pipeline_get"), prompt=DESIGNER_PROMPT,
        description="Writes a pipeline definition from a description and submits it for checking."),
}
