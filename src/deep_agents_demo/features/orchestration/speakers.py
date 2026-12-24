"""Who speaks next in a room, when the moderator agent decides it: the interface a speaker
policy has, and the moderator's. The fixed formats' policies are in room_formats.py."""
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from deep_agents_demo.features.orchestration.room_decisions import (
    DEFAULT_ASK,
    Decision,
    RoomState,
    Turn,
    parse_decision,
)
from deep_agents_demo.features.orchestration.runner import _RunFailed

if TYPE_CHECKING:
    from deep_agents_demo.features.orchestration.rooms import RoomRunner


class SpeakerPolicy(Protocol):
    """Decides the room's next step from its state."""

    def pick(self, state: RoomState) -> Decision: ...


class ModeratorPolicy:
    """Asks the moderator agent who speaks next (or that the room is done). A failed
    moderator run hands the turn to rotation, and says so in the transcript."""

    def __init__(self, runner: "RoomRunner"):
        self.runner, self.calls = runner, 0

    def pick(self, state: RoomState) -> Decision:
        self.calls += 1
        runner = self.runner
        if self.calls == 1:  # the first call lists every opening; later calls keep the window
            state = replace(state, recent=list(runner.entries))
        base = f"{runner.thread}:room:{runner.room_id}"
        try:
            text = runner._run_agent("moderator", runner._moderator_input(state),
                                     f"{base}:{self.calls}:moderator")
        except _RunFailed as error:
            runner.lines.append(f"*(the moderator could not answer: {error})*")
            runner.lines.append(f"*(the moderator named no participant; {state.rotation_next} speaks next)*")
            return Decision("next", (Turn(state.rotation_next, DEFAULT_ASK),), source="rotation")
        decision = parse_decision(text, state.participants, state.rotation_next)
        if decision.source == "rotation":  # the speaker gets the unreadable reply as the question
            runner.lines.append(f"*(the moderator named no participant; {state.rotation_next} speaks next)*")
            decision = replace(decision, turns=(Turn(state.rotation_next, text.strip() or DEFAULT_ASK),))
        return decision
