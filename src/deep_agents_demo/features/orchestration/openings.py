"""A room's opening round: each participant answers alone before the discussion. The
read-only ones open side by side, the others one by one, and what was said is recorded in
participant order. It works on the RoomRunner it is given, which also runs the later turns."""
import threading
from typing import TYPE_CHECKING

from deep_agents_demo.features.orchestration.limits import _WrapUp
from deep_agents_demo.features.orchestration.pool import DaemonPool
from deep_agents_demo.features.orchestration.room_decisions import parse_position
from deep_agents_demo.features.orchestration.runner import (
    LockedSink,
    _RunFailed,
    _StepRun,
)
from deep_agents_demo.features.orchestration.swarms import (
    WorkerAccess,
    _RefuseApprovals,
)
from deep_agents_demo.models.agents import READ_ONLY
from deep_agents_demo.models.events import StepStarted

if TYPE_CHECKING:
    from deep_agents_demo.features.orchestration.rooms import RoomRunner

POSITION_INSTRUCTION = ("End with a line POSITION: <your position in one sentence> "
                        "(confidence: low|medium|high).")


def opening_input(room_format, question: str) -> str:
    """What a participant is asked in its opening."""
    return (f"Question: {question}\n\n{room_format.instructions}\n\n"
            "Give your own answer first. The others answer separately; "
            "you will see their answers afterwards.\n\n"
            "Reply with your answer only: a few short paragraphs.\n\n" + POSITION_INSTRUCTION)


def _tools_line(names: list[str]) -> str:
    """Tool names in first-use order, a count where one was called more than once: "ls, read_file ×2"."""
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    return ", ".join(f"{name} ×{count}" if count > 1 else name for name, count in counts.items())


class _Ended(Exception):
    """The user ended the room (or stopped it) between openings: the room's ``ended_by``."""

    def __init__(self, choice: str):
        super().__init__(choice)
        self.choice = choice


class _Openings:
    """The steps of the openings, as the threads that run them see them: a step starts when its
    opening does (on its own thread), and finishes once, whichever comes first: its run's end or a stop."""

    def __init__(self, runner: "RoomRunner"):
        self.runner, self.lock = runner, threading.Lock()
        self.started: list[_StepRun] = []
        self.closed: set[str] = set()

    def start(self, name: str, number: int, total: int) -> _StepRun:
        step = _StepRun("room", number, total, name)
        step.attempts = 1  # an opening is one attempt
        with self.lock:
            self.started.append(step)
        if not self.runner.quiet:
            self.runner.sink.emit(StepStarted(step.id, "room", number, total, name))
        return step

    def finish(self, step: _StepRun, status: str, text: str = "") -> None:
        with self.lock:
            if step.id in self.closed:
                return
            self.closed.add(step.id)
        self.runner.finish_step(step, status, text)

    def abandon(self) -> None:
        """A stop: every opening that started and has not finished is finished as stopped."""
        with self.lock:
            pending = [step for step in self.started if step.id not in self.closed]
        for step in pending:
            self.finish(step, "stopped")


class OpeningRound:
    """The opening round of the room that ``runner`` is running."""

    def __init__(self, runner: "RoomRunner"):
        self.runner = runner

    def open_round(self, question: str, names: list[str], turns: int) -> tuple[int, BaseException | None]:
        """The opening round. The read-only participants open side by side on up to ``max_parallel``
        threads; the rest open one by one after them, and Ctrl+C is honoured before each of those (the
        user's turn, as between any two turns). Every opening is held and recorded at the end, in
        participant order, whatever the finish order. A budget cut in the wave is the user's question,
        asked here on the room's thread: "continue" reruns the cut openings, anything else (or no
        interaction) ends the room the way a cut turn does. Returns (turns used, the exception that
        ends the room or None)."""
        runner = self.runner
        read_only: frozenset[str] = getattr(runner.make, "read_only", frozenset()) if runner.max_parallel > 1 else frozenset()
        parallel = [name for name in names if name in read_only][:max(0, runner.max_turns - turns)]
        others = [name for name in names if name not in parallel]
        held: dict[str, tuple[str, str]] = {}  # participant -> (status, text) of its opening
        ledger = _Openings(runner)
        stop: BaseException | None = None
        counter = turns  # the step numbers: one per opening, and one more for each rerun
        original, runner.sink = runner.sink, LockedSink(runner.sink)  # the openings share the sink
        try:
            try:
                if parallel:
                    counter = self._open_parallel(question, parallel, counter, held, ledger)
                    turns += len(parallel)
                cut = [name for name in parallel if held[name][0] == "cut"]
                if cut and runner._continue_after_budget():
                    runner.budget.extend()
                    for name in cut:  # runs again on a fresh thread, as a budget continue does
                        runner.threads[name] = runner.threads.get(
                            name, f"{runner.thread}:room:{runner.room_id}:{name}") + "+"
                        counter += 1
                        self._open_one(name, question, counter, held, ledger)
                        if held[name][0] == "cut":
                            break
                    cut = [name for name in cut if held[name][0] == "cut"]
                if cut:  # the user wrapped up, or cannot be asked: the room ends with what it has
                    stop = _WrapUp(held[cut[0]][1])
                else:
                    for name in others:
                        if turns >= runner.max_turns:
                            break
                        if runner.pause_requested:  # Ctrl+C: the user's turn before this opening
                            self._record_openings(names, held)  # the openings so far come before the user's words
                            held.clear()
                            choice = runner._step_in()
                            if choice in ("user", "stopped"):
                                stop = _Ended(choice)
                                break
                        turns += 1
                        counter += 1
                        self._open_one(name, question, counter, held, ledger)
                        if held[name][0] == "cut":
                            stop = _WrapUp(held[name][1])
                            break
            except KeyboardInterrupt:  # a second Ctrl+C: nothing waits for the openings, nothing more shows
                runner.budget.drain()
                ledger.abandon()
                runner.sink.close()
                raise
        finally:
            self._record_openings(names, held)
            runner.sink = original
        return turns, stop

    def _open_parallel(self, question: str, names: list[str], turns: int, held: dict, ledger) -> int:
        """The wave: each read-only opening on a pool thread, at most ``max_parallel`` at a time.
        Their text is not streamed (the openings would garble the one answer box); once the wave
        is done, each held opening is shown whole, in participant order. Returns the turns counted."""
        runner = self.runner
        pool = DaemonPool(runner.max_parallel)
        futures = {}
        try:
            for offset, name in enumerate(names):
                runner.say(f"{runner.label} opening: {name}")
                futures[name] = pool.submit(self._worker_opening, name, question, turns + offset + 1, ledger)
            try:
                runner._wait(list(futures.values()))
            except KeyboardInterrupt:  # the openings still running are abandoned, not waited for
                running = sum(1 for future in futures.values() if future.running())
                if running:  # their daemon threads don't hold up quitting the chat
                    runner._stop_noticed = True
                    runner.say(f"{runner.label} Stopped. {running} request(s) still running were abandoned.")
                raise
        finally:  # every exit, an error included: idle workers must not stay blocked on the queue
            pool.shutdown(cancel_pending=True)  # on the normal path every future is already done
        for name in names:
            status, text, tools = futures[name].result()
            held[name] = (status, text)
            used = f"tools: {_tools_line(tools)}\n" if tools else ""  # the tools it called, unseen while it ran
            if status == "done":
                runner.say(f"{name} (opening):\n{used}{text.strip()}")
            elif status == "cut" and text.strip():
                runner.say(f"{name} (opening, cut short):\n{used}{text.strip()}")
            elif status == "failed":
                runner.say(f"{name} (opening) could not answer: {text}")
        return turns + len(names)

    def _worker_opening(self, name: str, question: str, number: int, ledger) -> tuple[str, str, list[str]]:
        """One read-only opening, on a pool thread. Its step starts here (so its timer runs from when it
        runs), with its one attempt, refused approvals, the read-only tool limit, and no question about
        the budget. Returns (status, text, tools it called); a stop is reported as "stopped", not raised."""
        runner = self.runner
        step = ledger.start(name, number, runner.max_turns)
        try:
            status, text = self._opening(name, question, step, approvals=_RefuseApprovals(),
                                         extra=(WorkerAccess(allowed=READ_ONLY),), ask_on_budget=False,
                                         shown=False)  # shown whole after the wave (see _open_parallel)
        except KeyboardInterrupt:  # the room was stopped while this ran
            status, text = "stopped", ""
        ledger.finish(step, status, text)
        return status, text, step.tools_used()

    def _open_one(self, name: str, question: str, number: int, held: dict, ledger) -> None:
        """A sequential opening, on the room's own thread (its budget questions are asked as usual)."""
        runner = self.runner
        runner.say(f"{runner.label} opening: {name}")
        step = ledger.start(name, number, runner.max_turns)
        status, text = self._opening(name, question, step)
        ledger.finish(step, status, text)
        held[name] = (status, text)

    def _opening(self, name: str, question: str, step, **options) -> tuple[str, str]:
        """One opening's run: (status, text) with status done, failed or cut (text: a budget wrap-up's
        partial). A KeyboardInterrupt is not caught here."""
        runner = self.runner
        try:
            return "done", runner._participant_run(name, question, None, step=step, **options)
        except _RunFailed as error:
            return "failed", str(error)
        except _WrapUp as wrap:
            return "cut", str(wrap.args[0]) if wrap.args else ""

    def _hold_position(self, name: str, text: str) -> None:
        runner = self.runner
        held = parse_position(text)
        if held is not None:  # a reply without a POSITION line keeps the last one
            runner.positions[name] = {"position": held[0], "confidence": held[1]}

    def _record_openings(self, names: list[str], held: dict) -> None:
        """The openings that ran, into the transcript in participant order."""
        runner = self.runner
        for name in names:
            if name not in held:
                continue
            status, text = held[name]
            who = f"{name} (opening)"
            if status == "done":
                runner.answers[name] = text
                self._hold_position(name, text)
                runner._record(who, text, author=name)
            elif status == "cut":
                partial = text.strip()
                if partial:
                    self._hold_position(name, partial)
                    runner._record(who, partial, author=name)
                runner.lines.append(f"*({who}'s turn was cut short: the request budget ran out)*")
            elif status == "failed":
                runner.lines.append(f"*({who} could not answer: {text})*")
