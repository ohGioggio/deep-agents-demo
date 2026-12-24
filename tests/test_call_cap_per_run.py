"""The subagent call cap counts per run: a room participant keeps answering, an approval doesn't reset it."""
import unittest

from recording_ui import Approver
from test_agents import ALL_AGENT, SEEN, agent_from, call
from test_orchestration import Workspace, WorkerTests, reply
from test_rooms import RoomBase

from deep_agents_demo.features.guardrails.feature import Guardrails

QUICK = "---\nname: quick\ndescription: d\nmaxTurns: 1\n---\nBe quick.\n"


class RoomCapTests(RoomBase):
    def test_a_participant_answers_on_every_turn(self):
        runner = self.runner(*[reply(f"Point {i}.\nPOSITION: p{i} (confidence: low)") for i in range(6)],
                             reply("Sum."), extra_agents=[QUICK], room_format="roundrobin", max_turns=6)
        outcome = self.room(runner, participants=("quick", "critic"))
        text = runner.transcript_text()
        self.assertNotIn("Partial result", text)
        self.assertIn("Point 4.", text)  # quick's third turn
        self.assertEqual(outcome["turns"], 6)


class ResumeCapTests(Workspace):
    make, run_worker = WorkerTests.make, WorkerTests.run_worker

    def test_the_cap_holds_across_an_approval_and_restarts_with_the_next_run(self):
        (self.root / "notes.md").write_text("x")
        make = self.make(call("delete", {"file_path": "/notes.md"}, "d"), call("ls", {"path": "/"}, "l1"),
                         call("ls", {"path": "/"}, "l2"), features=[Guardrails.feature()],
                         agents=[agent_from(ALL_AGENT)], max_calls=2)
        graph = make("helper")
        config = {"configurable": {"thread_id": "w"}}
        self.run_worker(graph, Approver(ask=lambda _: "a", say=lambda *_: None))
        self.assertFalse((self.root / "notes.md").exists())
        self.assertEqual(len([k for k, _ in SEEN if k == "messages"]), 2)
        self.assertIn("Partial result", str(graph.get_state(config).values["messages"][-1].content))
        self.run_worker(graph)  # a new message: the count starts again
        self.assertEqual(len([k for k, _ in SEEN if k == "messages"]), 4)


del WorkerTests  # its own tests run in test_orchestration

if __name__ == "__main__":
    unittest.main()
