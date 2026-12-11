"""The decide.* pipeline steps on the decision model: ops, validation, capability, save, run, log, docs.
No network: a scripted FakeDecisionModel stands in for the provider."""
import json
import re
import shlex
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import real_data_guard
from deepagents.backends import FilesystemBackend
from fake_decision_model import ECHOED, FakeDecisionModel, choice, noul, reply, score
from langchain_core.decisions import Choice, Noul, Score
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_agents import Model

from deep_agents_demo.config import ChatSettings, MemorySettings, Paths, Settings
from deep_agents_demo.core.decisions import LoggedDecisionModel
from deep_agents_demo.core.secrets import redact
from deep_agents_demo.features.files.feature import deliver_file
from deep_agents_demo.features.pipelines import docs
from deep_agents_demo.features.pipelines.designer import designer_prompt
from deep_agents_demo.features.pipelines.folder import ChatFolder
from deep_agents_demo.features.pipelines.ops import CATALOG, NodeFailed, OpContext, capabilities
from deep_agents_demo.features.pipelines.runner import PipelineRunner
from deep_agents_demo.features.pipelines.schema import check_value
from deep_agents_demo.features.pipelines.service import PipelineService
from deep_agents_demo.features.pipelines.validate import validate
from deep_agents_demo.models.approvals import Decision
from deep_agents_demo.models.events import StepFinished
from deep_agents_demo.persistence.decisions import DecisionLog
from deep_agents_demo.persistence.outputs import OutputStore
from deep_agents_demo.persistence.pipeline_runs import PipelineRunStore
from deep_agents_demo.persistence.versioned_store import PIPELINE_TABLES, VersionedStore
from deep_agents_demo.providers.decisions import DecisionError
from deep_agents_demo.providers.usage import CURRENT, Tally
from deep_agents_demo.startup import runtime as runtime_module
from deep_agents_demo.startup.resources import Resources
from deep_agents_demo.startup.runtime import build_runtime
from deep_agents_demo.startup.workspace import prepare_workspace
from deep_agents_demo.ui.cli.pipeline_command import PipelineCommands, parse_pipeline_command

NEEDS = "needs a decision model (set DECIDER_ENABLED=true)"
WARNING = "this pipeline needs a decision model (set DECIDER_ENABLED=true) before it can run"
ALL = frozenset({"model", "file_output", "decider"})
NO_DECIDER = frozenset({"model", "file_output"})
IDS = ("decide.check@1", "decide.classify@1", "decide.score@1")


def setUpModule():
    real_data_guard.install()


def ctx_for(decider, source="pipeline:p/n", user="alice"):
    return OpContext(run_id="r", node_id="n", model=None, folder=None, deliver=None, attachments=None, chat="c",
                     decider=decider, decision_source=source, user=user)


def run_op(op_id, args, decider, **kwargs):
    return CATALOG[op_id].run(ctx_for(decider, **kwargs), args)


def matches_schema(test, op_id, args, value):
    schema = CATALOG[op_id].output(args) if callable(CATALOG[op_id].output) else CATALOG[op_id].output
    test.assertEqual(check_value(schema, value), [], value)


def pipeline(node, switch_on=None):
    """One decide node `c`; with `switch_on` (a field of c) a switch to `hi` (>= 0.5) or `lo`."""
    nodes = [{"id": "c", **node}]
    control = {"start": "c", "next": {}}
    outputs = {"p": {"$ref": "nodes.c"}}
    if switch_on:
        nodes += [{"id": "route", "op": "switch", "routes": [
            {"when": {"left": {"$ref": switch_on}, "op": "gte", "right": 0.7}, "go_to": "hi"},
            {"otherwise": "lo"}]},
            {"id": "hi", "op": "data.merge@1", "args": {"values": {"r": "hi"}}},
            {"id": "lo", "op": "data.merge@1", "args": {"values": {"r": "lo"}}}]
        control["next"] = {"c": ["route"]}
    return {"schema_version": 1, "description": "d", "inputs": {"text": {"type": "string", "default": "t"}},
            "nodes": nodes, "control": control, "outputs": outputs}


CHECK = {"op": "decide.check@1", "args": {"text": {"$ref": "inputs.text"}, "question": "Is it urgent?"}}
CLASSIFY = {"op": "decide.classify@1", "args": {"text": {"$ref": "inputs.text"},
                                                "labels": {"team": ["billing", "tech"]}}}
SCORE = {"op": "decide.score@1", "args": {"text": {"$ref": "inputs.text"}, "question": "How bad?",
                                          "levels": ["low", "mid", "high"]}}


class RegistryTests(unittest.TestCase):
    def test_three_ops_that_need_the_decider(self):
        for op_id in IDS:
            op = CATALOG[op_id]
            self.assertEqual((op.kind, op.needs), ("model", frozenset({"decider"})), op_id)

    def test_capabilities_adds_decider_only_when_told(self):
        s = SimpleNamespace(file_output="auto", disabled_tools=[])  # no .decider attribute
        self.assertEqual(capabilities(s), frozenset({"model", "file_output"}))
        self.assertEqual(capabilities(s, decider=True), frozenset({"model", "file_output", "decider"}))
        self.assertEqual(capabilities(s, decider=False), frozenset({"model", "file_output"}))

    def test_the_op_context_defaults(self):
        ctx = OpContext("r", "n", None, None, None, None, "c")
        self.assertEqual((ctx.decider, ctx.decision_source, ctx.user), (None, None, None))


class CheckOpTests(unittest.TestCase):
    def test_one_noul_with_only_the_given_criteria(self):
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.8)})])
        args = {"text": "my invoice", "question": "Is it urgent?", "yes": "a deadline"}
        out = run_op("decide.check@1", args, fake)
        self.assertEqual(out, {"probability": 0.8})
        matches_schema(self, "decide.check@1", args, out)
        [(state, questions, metadata)] = fake.calls
        self.assertEqual(state, "my invoice")
        [question] = questions.values()
        self.assertEqual(question, Noul(instructions="Is it urgent?", criteria={"true": "a deadline"}))
        self.assertEqual(question.criteria.false, None)

    def test_no_criteria_at_all(self):
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.1)})])
        run_op("decide.check@1", {"text": "t", "question": "Q?"}, fake)
        [question] = fake.calls[0][1].values()
        self.assertIsNone(question.criteria)
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.1)})])
        run_op("decide.check@1", {"text": "t", "question": "Q?", "no": "calm"}, fake)
        [question] = fake.calls[0][1].values()
        self.assertEqual(question.criteria.false, "calm")
        self.assertIsNone(question.criteria.true)

    def test_the_call_carries_source_and_user_in_the_metadata(self):
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.5)})])
        run_op("decide.check@1", {"text": "t", "question": "Q?"}, fake, source="pipeline:p/n", user="alice")
        metadata = fake.calls[0][2]
        self.assertEqual((metadata["decision_source"], metadata["decision_user"]), ("pipeline:p/n", "alice"))


class ClassifyOpTests(unittest.TestCase):
    LABELS = {"team": ["billing", "tech"], "urgency": ["high", "low"]}

    def answers(self):
        return reply({"team": choice("billing", {"billing": 0.9, "tech": 0.1}, 0.88),
                      "urgency": choice("low", {"high": 0.3, "low": 0.7}, 0.6)})

    def test_one_request_with_one_choice_per_field(self):
        fake = FakeDecisionModel(responses=[self.answers()])
        args = {"text": "x", "labels": self.LABELS, "instructions": "a support message"}
        out = run_op("decide.classify@1", args, fake)
        self.assertEqual(len(fake.calls), 1)
        questions = fake.calls[0][1]
        self.assertEqual(set(questions), {"team", "urgency"})
        for name, question in questions.items():
            self.assertIsInstance(question, Choice)
            self.assertEqual(question.criteria, {label: label for label in self.LABELS[name]})
            self.assertIn("a support message", str(question.instructions))
            self.assertIn(name, str(question.instructions))
        self.assertEqual(out["team"], {"label": "billing", "probabilities": {"billing": 0.9, "tech": 0.1},
                                       "confidence": 0.88})
        self.assertEqual(out["urgency"]["label"], "low")
        matches_schema(self, "decide.classify@1", args, out)

    def test_it_never_returns_null_and_the_docs_say_so(self):
        out = run_op("decide.classify@1", {"text": "x", "labels": self.LABELS}, FakeDecisionModel(
            responses=[self.answers()]))
        self.assertTrue(all(value["label"] is not None for value in out.values()))
        self.assertIn("other", docs._COMPUTED["decide.classify@1"])
        self.assertIn("never", docs._COMPUTED["decide.classify@1"])


class ScoreOpTests(unittest.TestCase):
    def test_the_probabilities_have_string_keys(self):
        fake = FakeDecisionModel(responses=[reply({"q": score(1.6, {0: 0.1, 1: 0.3, 2: 0.6}, 0.7)})])
        args = {"text": "x", "question": "How bad?", "levels": ["low", "mid", "high"]}
        out = run_op("decide.score@1", args, fake)
        self.assertEqual(out, {"score": 1.6, "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6}})
        matches_schema(self, "decide.score@1", args, out)
        [question] = fake.calls[0][1].values()
        self.assertEqual(question, Score(instructions="How bad?", criteria=["low", "mid", "high"]))


class DecisionErrorTests(unittest.TestCase):
    def test_a_decision_error_is_a_node_failure(self):
        fake = FakeDecisionModel(responses=[DecisionError("the decision provider is unavailable")])
        with self.assertRaises(NodeFailed) as caught:
            run_op("decide.check@1", {"text": "t", "question": "Q?"}, fake)
        self.assertEqual(caught.exception.code, "decider_error")
        self.assertIn("unavailable", caught.exception.message)

    def test_usage_goes_to_the_nodes_tally(self):
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.5)}, usage=(120, 7))])
        tally, token = Tally(), None
        token = CURRENT.set(tally)
        try:
            run_op("decide.check@1", {"text": "t", "question": "Q?"}, fake)
        finally:
            CURRENT.reset(token)
        self.assertEqual(tally.snapshot(), (1, 120, 7))

    def test_no_usage_and_no_tally_are_fine(self):
        run_op("decide.check@1", {"text": "t", "question": "Q?"},
               FakeDecisionModel(responses=[reply({"q": noul(0.5)}, usage=None)]))


class ValidateTests(unittest.TestCase):
    def codes(self, node, **kw):
        return [(d.code, d.path) for d in validate(pipeline(node), **kw)]

    def test_the_readable_capability_message(self):
        [d] = validate(pipeline(CLASSIFY), capabilities=NO_DECIDER)
        self.assertEqual(d.code, "capability_unavailable")
        self.assertEqual(d.message, f"'decide.classify@1' {NEEDS}")
        self.assertEqual(validate(pipeline(CLASSIFY), capabilities=ALL), [])
        self.assertEqual(validate(pipeline(CLASSIFY), capabilities=None), [])

    def test_other_capabilities_keep_their_wording(self):
        raw = {"op": "file.deliver@1", "args": {"name": "a.md", "content": "x"}}
        [d] = validate(pipeline(raw), capabilities=frozenset({"model"}))
        self.assertEqual(d.message, "'file.deliver@1' needs file_output, which is not available here")

    def test_levels_must_be_two_to_ten_strings(self):
        def with_levels(levels):
            return {"op": "decide.score@1", "args": {**SCORE["args"], "levels": levels}}
        for levels in (["a"], [str(i) for i in range(11)], []):
            self.assertTrue(self.codes(with_levels(levels), capabilities=ALL), levels)
        for levels in (["a", "b"], [str(i) for i in range(10)]):
            self.assertEqual(self.codes(with_levels(levels), capabilities=ALL), [], levels)

    def test_labels_values_must_be_non_empty_string_lists(self):
        def with_labels(labels):
            return {"op": "decide.classify@1", "args": {**CLASSIFY["args"], "labels": labels}}
        for labels in ({"team": []}, {"team": "billing"}, {"team": [1, 2]}, {"team": ["a", ""]}, {},
                       {"team": ["a"], "other": []}):
            self.assertTrue(self.codes(with_labels(labels), capabilities=ALL), labels)
        self.assertEqual(self.codes(with_labels({"team": ["a"], "u": ["x", "y"]}), capabilities=ALL), [])
        # a $ref inside a list of labels is how llm.classify takes input lists; the shape cannot be checked then
        refd = with_labels({"team": {"$ref": "inputs.cats"}})
        raw = pipeline(refd)
        raw["inputs"]["cats"] = {"type": "list", "items": "string"}
        self.assertEqual(validate(raw, capabilities=ALL), [])

    def test_a_switch_on_the_probability_resolves(self):
        raw = pipeline(CHECK, switch_on="nodes.c.probability")
        self.assertEqual(validate(raw, capabilities=ALL), [])
        raw = pipeline(SCORE, switch_on="nodes.c.probabilities.2")
        raw["outputs"] = {"p": {"$ref": "nodes.c.score"}}
        self.assertEqual(validate(raw, capabilities=ALL), [])
        raw = pipeline(CLASSIFY, switch_on="nodes.c.team.confidence")
        raw["outputs"] = {"p": {"$ref": "nodes.c.team.label"}}
        self.assertEqual(validate(raw, capabilities=ALL), [])


class Harness(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        files = self.root / "files"
        files.mkdir()
        self.folder = ChatFolder(FilesystemBackend(root_dir=files, virtual_mode=True), "", "local", files)
        self.outputs = OutputStore(self.root / "out")
        self.store = PipelineRunStore(self.root / "runs.db")
        self.addCleanup(self.store.close)
        self.events = []

    def runner(self, decider, capabilities=ALL, user="alice", name="p"):
        def context(run_id, node_id):
            return OpContext(run_id=run_id, node_id=node_id, model=None, folder=self.folder,
                             deliver=partial(deliver_file, self.outputs, user, "c"), attachments=None, chat="c",
                             decider=decider)
        sink = SimpleNamespace(emit=self.events.append)
        return PipelineRunner(store=self.store, catalog=CATALOG, checkpointer=InMemorySaver(), context=context,
                              chat_thread=f"{user}:c", user=user, chat="c", sink=sink,
                              capabilities=capabilities, pid=1, host="h")

    @staticmethod
    def start(definition, name="p"):
        return {"action": "start", "pipeline": name, "revision": 1, "definition": definition, "inputs": {}}


class RunTests(Harness):
    def statuses(self, run_id):
        return {n.node: n.status for n in self.store.nodes(run_id)}

    def test_a_switch_on_the_probability_takes_the_right_branch(self):
        for probability, taken in ((0.71, "hi"), (0.69, "lo")):
            with self.subTest(probability=probability):
                fake = FakeDecisionModel(responses=[reply({"q": noul(probability)})])
                result = self.runner(fake).run(self.start(pipeline(CHECK, "nodes.c.probability")))
                self.assertEqual(result.status, "completed", result.error)
                statuses = self.statuses(result.run_id)
                other = "lo" if taken == "hi" else "hi"
                self.assertEqual((statuses[taken], statuses[other]), ("ok", "skipped"))

    def test_a_switch_on_a_score_probability_by_level(self):
        fake = FakeDecisionModel(responses=[reply({"q": score(1.7, {0: 0.1, 1: 0.2, 2: 0.7})})])
        raw = pipeline(SCORE, "nodes.c.probabilities.2")
        raw["outputs"] = {"p": {"$ref": "nodes.c.score"}}
        result = self.runner(fake).run(self.start(raw))
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(self.statuses(result.run_id)["hi"], "ok")

    def test_a_decider_error_fails_the_node_and_the_run(self):
        fake = FakeDecisionModel(responses=[DecisionError("the decision provider is unavailable")])
        result = self.runner(fake).run(self.start(pipeline(CHECK)))
        self.assertEqual((result.status, result.error["code"]), ("failed", "decider_error"))
        self.assertEqual(self.statuses(result.run_id), {"c": "failed"})

    def test_the_nodes_report_shows_its_tokens(self):
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.9)}, usage=(120, 7))])
        outer = Tally()
        token = CURRENT.set(outer)
        try:
            result = self.runner(fake).run(self.start(pipeline(CHECK)))
        finally:
            CURRENT.reset(token)
        self.assertEqual(result.status, "completed", result.error)
        [finished] = [e for e in self.events if isinstance(e, StepFinished) and e.run_id.endswith(":c")]
        self.assertEqual((finished.input_tokens, finished.output_tokens, finished.model_calls), (120, 7, 1))
        self.assertEqual(outer.snapshot(), (1, 120, 7))  # the turn's totals too

    def test_a_run_with_the_decider_off_never_starts(self):
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.9)})])
        result = self.runner(fake, capabilities=NO_DECIDER).run(self.start(pipeline(CHECK)))
        self.assertEqual((result.status, result.error["code"]), ("failed", "invalid_definition"))
        self.assertIn(NEEDS, result.error["message"])
        self.assertEqual(self.store.nodes(result.run_id), [])
        self.assertEqual(fake.calls, [])

    def test_resume_with_the_decider_turned_off_is_refused(self):
        raw = pipeline(CHECK)
        self.store.create("alice", "c", "r1", "p", 1, json.dumps(raw), {}, 1, "h")
        result = self.runner(None, capabilities=NO_DECIDER).run({"action": "resume", "run_id": "r1"})
        self.assertEqual((result.status, result.error["code"]), ("refused", "capability_unavailable"))
        self.assertIn(NEEDS, result.error["message"])
        self.assertEqual(self.store.nodes("r1"), [])

    def test_each_call_is_logged_with_the_pipeline_node_and_the_user(self):
        log = DecisionLog(self.root / "decisions.sqlite", redact=redact)
        self.addCleanup(log.close)
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.9)})])
        decider = LoggedDecisionModel(fake, log)
        result = self.runner(decider, user="bob").run(self.start(pipeline(CHECK), name="triage"))
        self.assertEqual(result.status, "completed", result.error)
        [row] = log.recent("bob")
        self.assertEqual((row.source, row.user), ("pipeline:triage/c", "bob"))
        self.assertEqual(log.recent("alice"), [])

    def test_the_runner_resumes_with_the_stored_pipeline_name(self):
        log = DecisionLog(self.root / "decisions.sqlite", redact=redact)
        self.addCleanup(log.close)
        self.store.create("bob", "c", "r1", "stored-name", 1, json.dumps(pipeline(CHECK)), {}, 1, "h")
        self.store.finish("r1", "stopped", pid=1, host="h")
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.9)})])
        result = self.runner(LoggedDecisionModel(fake, log), user="bob").run({"action": "resume", "run_id": "r1"})
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual([r.source for r in log.recent("bob")], ["pipeline:stored-name/c"])


LONG = {"billing": 0.9985325527807435, "tech": 0.0014674472192565}


class RoundingTests(Harness):
    def test_outputs_are_rounded_to_four_decimals(self):
        out = run_op("decide.check@1", {"text": "t", "question": "Q?"},
                     FakeDecisionModel(responses=[reply({"q": noul(0.9985325527807435)})]))
        self.assertEqual(out, {"probability": 0.9985})
        out = run_op("decide.classify@1", {"text": "t", "labels": {"c": ["billing", "tech"]}}, FakeDecisionModel(
            responses=[reply({"c": choice("billing", LONG, 0.9980434037076577)})]))
        self.assertEqual(out["c"], {"label": "billing", "probabilities": {"billing": 0.9985, "tech": 0.0015},
                                    "confidence": 0.998})
        out = run_op("decide.score@1", {"text": "t", "question": "Q?", "levels": ["a", "b", "c"]},
                     FakeDecisionModel(responses=[reply({"q": score(1.9072837645100633,
                                                                     {0: 0.0047901784, 1: 0.1, 2: 0.8952098216})})]))
        self.assertEqual(out, {"score": 1.9073, "probabilities": {"0": 0.0048, "1": 0.1, "2": 0.8952}})

    def test_a_threshold_branch_on_a_rounded_value_takes_the_right_path(self):
        for probability, taken in ((0.70004, "hi"), (0.69996, "hi"), (0.6999, "lo")):
            fake = FakeDecisionModel(responses=[reply({"q": noul(probability)})])
            result = self.runner(fake).run(self.start(pipeline(CHECK, "nodes.c.probability")))
            statuses = {n.node: n.status for n in self.store.nodes(result.run_id)}
            self.assertEqual(statuses[taken], "ok", probability)

    def test_the_log_keeps_the_raw_answer(self):
        log = DecisionLog(self.root / "decisions.sqlite", redact=redact)
        self.addCleanup(log.close)
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.9985325527807435)})])
        out = run_op("decide.check@1", {"text": "t", "question": "Q?"}, LoggedDecisionModel(fake, log), user="alice")
        self.assertEqual(out["probability"], 0.9985)
        [row] = log.recent("alice")
        self.assertEqual(json.loads(row.answer_json)["answer"]["noul"], 0.9985325527807435)

    def test_the_triage_report_passes_the_deliver_check(self):
        from deep_agents_demo.features.files.validate import validate as deliver_check
        fake = FakeDecisionModel(responses=[reply({
            "category": choice("billing", {"billing": 0.9985325527807433, "other": 0.10726349293045524}, 0.9980434037076577),
            "urgency": choice("high", {"high": 0.8609256467650948, "low": 0.1390743532349052}, 0.8609256467650948)})])
        found = run_op("decide.classify@1", {"text": "t", "labels": {"category": ["billing", "other"],
                                                                    "urgency": ["high", "low"]}}, fake)
        report = CATALOG["report.render@1"].run(ctx_for(None), {"format": "markdown", "title": "Triage", "sections": [
            {"heading": "Category", "value": found["category"]}, {"heading": "Urgency", "value": found["urgency"]}]})
        self.assertIsNone(deliver_check("triage-01.md", report["content"].encode("utf-8")))


class SaveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = VersionedStore(self.root / "p.sqlite", PIPELINE_TABLES)
        self.addCleanup(self.store.close)
        self.out = []
        self.session = SimpleNamespace(say=lambda *a, **k: self.out.append(" ".join(map(str, a))),
                                       ask=lambda prompt: "")

    def service(self, caps):
        return PipelineService(self.store, "alice", capabilities=caps)

    def test_a_decide_pipeline_is_saved_with_a_warning_while_the_decider_is_off(self):
        service = self.service(NO_DECIDER)
        candidate = service.prepare("p", pipeline(CHECK), edit=False)
        self.assertEqual(candidate.request.errors, ())
        self.assertEqual(candidate.warnings, [WARNING])
        self.assertEqual(service.save(candidate), 1)
        self.assertEqual([name for name, *_ in service.list()], ["p"])

    def test_no_warning_when_the_decider_is_on_or_the_pipeline_does_not_need_it(self):
        self.assertEqual(self.service(ALL).prepare("p", pipeline(CHECK), edit=False).warnings, [])
        plain = pipeline({"op": "data.merge@1", "args": {"values": {"a": 1}}})
        self.assertEqual(self.service(NO_DECIDER).prepare("q", plain, edit=False).warnings, [])
        self.assertEqual(PipelineService(self.store, "alice").prepare("r", pipeline(CHECK), edit=False).warnings, [])

    def test_a_file_deliver_pipeline_still_saves_without_file_output(self):
        service = self.service(frozenset({"model"}))
        raw = pipeline({"op": "file.deliver@1", "args": {"name": "a.md", "content": "x"}})
        candidate = service.prepare("d", raw, edit=False)
        self.assertEqual((candidate.request.errors, candidate.warnings), ((), []))
        self.assertEqual(service.save(candidate), 1)

    def test_an_invalid_pipeline_is_still_refused(self):
        service = self.service(ALL)
        bad = pipeline({**SCORE, "args": {**SCORE["args"], "levels": ["only"]}})
        candidate = service.prepare("b", bad, edit=False)
        self.assertTrue(candidate.request.errors)
        with self.assertRaises(ValueError):
            service.save(candidate)

    def test_create_from_a_file_saves_and_shows_the_warning(self):
        path = self.root / "d.json"
        path.write_text(json.dumps(pipeline(CHECK)), encoding="utf-8")
        interaction = SimpleNamespace(decide=lambda request: Decision(True))
        commands = PipelineCommands(SimpleNamespace(pipelines=self.service(NO_DECIDER)), self.session, interaction)
        commands.handle(parse_pipeline_command(f"create d --from {shlex.quote(str(path))}"))
        text = "\n".join(self.out)
        self.assertIn("Saved d revision 1.", text)
        self.assertIn(WARNING, text)

    def test_check_with_the_decider_off_reports_the_readable_message(self):
        result = self.service(NO_DECIDER).check(pipeline(CLASSIFY))
        self.assertEqual([d.message for d in result.diagnostics], [f"'decide.classify@1' {NEEDS}"])
        self.assertEqual(self.service(ALL).check(pipeline(CLASSIFY)).diagnostics, [])
        self.assertEqual(self.service(ALL).check(pipeline(CLASSIFY)).model, 1)  # kind "model" counts


class WiringTests(unittest.TestCase):
    def test_both_runtime_call_sites_pass_the_decider(self):
        source = (Path(__file__).parent.parent / "src" / "deep_agents_demo" / "startup" / "runtime.py").read_text("utf-8")
        calls = re.findall(r"capabilities\(settings[^)]*\)", source)
        self.assertEqual(len(calls), 2, calls)
        self.assertTrue(all("decider=resources.decider is not None" in call for call in calls), calls)
        self.assertIn("decider=resources.decider", source)

    def run_through_the_runtime(self, decider):
        """Run a one-step decide pipeline with the runner the app itself builds (startup/runtime.py)."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        settings = Settings(
            chat=ChatSettings(api_key="unused", model="unused", base_url=None),
            memory=MemorySettings(enabled=False), rag_enabled=False,
            paths=Paths(data=root / "data", workspace=root / "ws", checkpoints=root / "data" / "checkpoints.sqlite"))
        prepare_workspace(settings)
        with patch.object(runtime_module, "chat_model", return_value=Model(responses=[AIMessage(content="hi")])), \
                Resources.open(settings) as resources:
            resources.decider = decider
            runtime = build_runtime(resources, "alice", chat="c1")
            runner = runtime.pipeline_runner(SimpleNamespace(emit=lambda event: None))
            result = runner.run({"action": "start", "pipeline": "p", "revision": 1, "definition": pipeline(CHECK),
                                 "inputs": {}})
            nodes = resources.pipeline_runs.nodes(result.run_id) if result.run_id else []
        return result, nodes

    def test_a_decide_step_run_by_the_apps_runner_asks_the_runtimes_decider(self):
        fake = FakeDecisionModel(responses=[reply({"q": noul(0.8)})])
        result, nodes = self.run_through_the_runtime(fake)
        self.assertEqual(result.status, "completed", result.error)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0][0], "t")  # the pipeline's text reached the decider

    def test_without_a_decider_the_apps_runner_refuses_before_any_node_starts(self):
        result, nodes = self.run_through_the_runtime(None)
        self.assertEqual((result.status, result.error["code"]), ("failed", "invalid_definition"))
        self.assertIn(NEEDS, result.error["message"])
        self.assertEqual(nodes, [])


class DocsTests(unittest.TestCase):
    def test_the_hint_names_the_setting(self):
        self.assertIn("DECIDER_ENABLED", docs.ERRORS["capability_unavailable"][1])

    def test_the_guide_has_the_ops_and_the_designer_fallback(self):
        guide = docs.llm_guide()
        for op_id in IDS:
            self.assertIn(op_id, guide)
        self.assertIn("`capability_unavailable` for `decider`, use `llm.classify@1` instead", guide)
        self.assertLessEqual(len(guide.encode()), 28 * 1024)

    def test_the_designer_prompt_still_builds(self):
        self.assertIn("decide.check@1", designer_prompt())

    def test_labels_and_levels_are_noted(self):
        self.assertIn(("decide.classify@1", "labels"), docs._NOTES)
        self.assertIn(("decide.score@1", "levels"), docs._NOTES)


if __name__ == "__main__":
    unittest.main()
