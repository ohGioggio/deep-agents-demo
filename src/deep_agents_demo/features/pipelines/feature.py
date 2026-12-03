"""The pipeline-designer's tools: submit a definition, read the op catalog, read a saved pipeline.

They belong to that one built-in agent (``only_for``); no other agent is given them.
"""
from __future__ import annotations

from typing import Any

from langchain.tools import ToolRuntime, tool

from deep_agents_demo.core.feature import Feature

from .definition import canonical_json, parse_definition
from .docs import render_ops, render_op
from .ops import CATALOG
from .service import PipelineService, format_diagnostic
from .validate import validate

AGENT = "pipeline-designer"
MAX_SUBMISSIONS = 3
NOT_DESIGNING = "pipeline_submit works only inside /pipeline create or edit"
LIMIT = (f"Submission limit reached ({MAX_SUBMISSIONS}); stop and reply that you could not produce "
         "a valid pipeline.")


def _report(holder, n: int, accepted: bool, problems) -> None:
    """Tell the design's observer about a submission; what it does must never fail the tool."""
    if holder.on_submit is not None:
        try:
            holder.on_submit(n, accepted, problems)
        except Exception:
            pass


def pipelines_feature(service: PipelineService) -> Feature:
    @tool
    def pipeline_submit(definition: Any, runtime: ToolRuntime) -> str:
        """Submit the pipeline definition (the JSON object itself, not text around it). Returns
        "accepted", or the problems found: fix them and submit again."""
        config = getattr(runtime, "config", None) or {}
        holder = service.design_holder((config.get("configurable") or {}).get("thread_id"))
        if holder is None:
            return NOT_DESIGNING
        with holder.lock:  # parallel calls in one reply run concurrently
            if holder.submissions >= MAX_SUBMISSIONS:
                _report(holder, holder.submissions + 1, False, None)
                return LIMIT
            holder.submissions += 1
            problems = validate(definition, capabilities=service.capabilities)
            if problems:
                holder.candidate, holder.diagnostics = None, list(problems)
                _report(holder, holder.submissions, False, list(problems))
                return "\n".join(format_diagnostic(d) for d in problems)
            holder.candidate = parse_definition(definition).raw
            holder.diagnostics = []
            _report(holder, holder.submissions, True, [])
            return "accepted"

    @tool
    def pipeline_catalog(op: str | None = None) -> str:
        """The ops a pipeline can use, with their arguments and outputs. op: one op id such as
        "llm.classify@1" for just that op (optional)."""
        if op is None:
            return render_ops(compact=True)
        if op not in CATALOG:
            return f"Unknown op {op!r}. Ops: {', '.join(CATALOG)}."
        return render_op(op, compact=True)

    @tool
    def pipeline_get(name: str, revision: int | None = None) -> str:
        """The saved pipeline NAME as JSON, to build on. revision: an older revision (optional)."""
        try:
            service.get(name)
        except KeyError:
            return f"No pipeline named {name}."
        try:
            number, raw, retired = service.get(name, revision)
        except KeyError:
            return f"No revision {revision} of {name}."
        if retired:
            return f"{name} was deleted; its history is kept but it can't be used."
        return canonical_json(raw)

    return Feature(name="pipelines", tools=(pipeline_submit, pipeline_catalog, pipeline_get), only_for=(AGENT,))
