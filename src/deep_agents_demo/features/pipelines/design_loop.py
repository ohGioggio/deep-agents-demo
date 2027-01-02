"""``design(...)``: run the pipeline-designer for one request and hand back a Candidate for the
usual preview, approve and save flow. The designer fixes its own mistakes inside one turn (it sees
``pipeline_submit``'s problems and submits again, at most three times in all)."""
import secrets
from dataclasses import dataclass, field, replace

from deep_agents_demo.core.turns import run_turn

from .definition import canonical_json
from .service import Candidate, PipelineService

DESIGNER = "pipeline-designer"
REFUSED_REPLACED = "your agent 'pipeline-designer' replaces the built-in one; rename it to use /pipeline create"
NUDGE = "You did not call pipeline_submit. Submit the pipeline definition with pipeline_submit now."
RECURSION_LIMIT = 200  # a few submissions plus catalog lookups; the submission cap bounds the rest


class DesignRefused(Exception):
    """The design can't start (the message says why)."""


@dataclass
class DesignResult:
    candidate: Candidate | None
    diagnostics: list = field(default_factory=list)  # the last refusal's problems when no candidate
    rounds: int = 0                                  # submissions the designer made
    thread: str = ""
    note: str = ""                                   # e.g. the designer's turn failed after a valid submission


class _Silent:
    def emit(self, event) -> None:
        pass


def _first_message(name: str, request: str, base) -> str:
    text = f"Pipeline name: {name}\n\nRequest: {request}"
    if base is not None:
        revision, definition = base
        text += f"\n\nYou are editing revision {revision}; current definition:\n{canonical_json(definition)}"
    return text


def design(service: PipelineService, make_worker, *, chat_thread: str, name: str, request: str,
           base: tuple[int, dict] | None, agents, sink=None, on_round=None) -> DesignResult:
    """Run the designer on its own thread. ``base`` is (revision, definition) of the pipeline being
    edited. Raises DesignRefused when the user's own agent replaces the built-in designer."""
    existing = agents.get(DESIGNER)
    if existing is not None and existing.source != "built-in":
        raise DesignRefused(REFUSED_REPLACED)
    thread = f"{chat_thread}:pipeline:design-{secrets.token_hex(4)}"
    config = {"configurable": {"thread_id": thread}, "recursion_limit": RECURSION_LIMIT}
    with service.open_design(thread) as holder:
        holder.on_submit = on_round
        worker = make_worker(DESIGNER)
        if worker is None:
            raise DesignRefused("the pipeline designer is not available")

        def turn(text: str) -> None:
            run_turn(worker, text, config, sink or _Silent(), label="pipeline designer",
                     show=sink is not None)

        note = ""
        try:
            turn(_first_message(name, request, base))
            if holder.submissions == 0:  # it ended without submitting: ask once more
                turn(NUDGE)
        except Exception as error:  # a limit or provider error; a valid submission already made is kept
            if holder.candidate is None:
                raise
            note = f"The designer stopped early ({type(error).__name__}: {error}); its last valid pipeline is kept."
        if holder.candidate is None:
            return DesignResult(None, list(holder.diagnostics), holder.submissions, thread)
        candidate = service.prepare(name, holder.candidate, edit=base is not None)
        if base is not None:
            if candidate.base_revision != base[0]:  # changed meanwhile: say so; saving conflicts
                warning = (f"Note: {name} changed to revision {candidate.base_revision} while the designer "
                           f"worked; saving will conflict.")
                request_ = candidate.request
                if request_ is not None:
                    candidate.request = replace(request_, summary=f"{warning}\n\n{request_.summary}")
            candidate.base_revision = base[0]  # a change made meanwhile must conflict at save
        return DesignResult(candidate, [], holder.submissions, thread, note)
