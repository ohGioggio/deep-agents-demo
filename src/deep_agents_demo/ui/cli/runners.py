"""What runs inside a chat turn besides the reply: the plan, room and swarm runners and /pipeline's
recorded turns, each under Ctrl+C's pause and stop."""
from deep_agents_demo.persistence.files import user_folder
from deep_agents_demo.ui.cli.interrupts import ctrl_c_controls
from deep_agents_demo.ui.cli.prompts import CliInteraction
from deep_agents_demo.ui.cli.render import CliRenderer


class _NewestWorkers:
    """The worker factory for plans and rooms, from the newest agents: an agent change
    approved earlier in this message is rebuilt in first, so a room can use an agent the
    user just made (the main agent's own ``task`` still gets it from the next message)."""

    def __init__(self, runtime):
        self.runtime = runtime

    def _current(self):
        from deep_agents_demo.startup.runtime import newest_worker_factory
        return newest_worker_factory(self.runtime)

    @property
    def names(self):
        return getattr(self._current(), "names", None)

    @property
    def read_only(self):
        return getattr(self._current(), "read_only", frozenset())

    def __call__(self, name, extra=()):
        return self._current()(name, extra)


def runners_for(runtime, settings, thread: str, approver, interactive: bool, quiet: bool = False,
                interaction=None, sink=None, notify=None) -> dict:
    """What answers non-approval pauses in a turn: the plan runner (run_plan), the room runner
    (start_room) and the swarm runner (run_swarm), all on this thread so approvals and Ctrl+C work."""

    from deep_agents_demo.features.orchestration.plans import PlanRunner
    from deep_agents_demo.features.orchestration.rooms import RoomRunner
    from deep_agents_demo.features.orchestration.swarms import SwarmRunner
    from deep_agents_demo.models.agents import READ_ONLY
    if runtime.make_worker is None:
        return {}
    interaction, sink = interaction or CliInteraction(), sink or CliRenderer()
    workers = _NewestWorkers(runtime)
    plans = PlanRunner(workers, approver, interaction, sink, thread=thread,
                       max_attempts=settings.plan_max_attempts,
                       budget=settings.orchestration_max_calls, interactive=interactive)
    plans.quiet = quiet

    def describe(name):
        agent = runtime.agents.get(name) if runtime.agents is not None else None
        return agent.description if agent else ""
    folder = user_folder(runtime.chats.user)
    rooms = RoomRunner(workers, approver, interaction, sink, thread=thread,
                       max_turns=settings.room_max_turns, budget=settings.orchestration_max_calls,
                       interactive=interactive, transcripts=settings.paths.workspace / "rooms" / folder,
                       describe=describe, recent_turns=settings.room_recent_turns,
                       opening_round=settings.room_opening_round, format=settings.room_format,
                       max_parallel=settings.swarm_max_parallel)
    rooms.quiet = quiet
    # A swarm's workers may read what the read-only tools and the enabled lookups read.
    swarms = SwarmRunner(workers, approver, interaction, sink, thread=thread,
                         budget=settings.orchestration_max_calls, interactive=interactive,
                         max_tasks=settings.swarm_max_tasks, max_parallel=settings.swarm_max_parallel,
                         reports=settings.paths.workspace / "swarms" / folder,
                         allowed_tools=frozenset(READ_ONLY) | getattr(runtime, "lookup_tools", frozenset()))
    swarms.quiet = quiet

    def with_ctrl_c(runner):
        return ctrl_c_runner(runner, interactive, notify)
    return {"run_plan": with_ctrl_c(plans), "start_room": with_ctrl_c(rooms),
            "run_swarm": with_ctrl_c(swarms)}


def ctrl_c_runner(runner, interactive: bool, notify=None):
    """Ctrl+C pauses the runner (twice: stops it) while it runs."""
    def run(request):
        with ctrl_c_controls(runner, interactive, getattr(runner, "notice_label", runner.label), notify=notify):
            return runner.run(request)
    return run


def pipeline_executor(runtime, recorder, sink, interactive: bool, notify=None):
    """What /pipeline run and resume call: ``execute(chat, text, name, request) -> RunResult``. Like /room,
    it is one recorded turn with a ``pipeline`` part, and Ctrl+C pauses or stops the runner."""
    def execute(chat, text, name, request):
        with recorder.turn(chat, text):
            runner = ctrl_c_runner(runtime.pipeline_runner(sink), interactive, notify)
            with recorder.scope("pipeline", name) as part:
                result = runner(request)
                if result.status in ("refused", "failed"):
                    part.status = result.status
                return result
    return execute


def pipeline_design_recorder(recorder):
    """What /pipeline create and edit with ``--`` call: ``record(chat, text, name, work)`` runs ``work()`` (the
    designer) as one recorded turn with a ``pipeline`` part, so /runs shows its steps and tokens. Ctrl+C
    reaches ``work`` as a KeyboardInterrupt; the turn is saved as interrupted."""
    def record(chat, text, name, work):
        with recorder.turn(chat, text):
            with recorder.scope("pipeline", name):
                return work()
    return record
