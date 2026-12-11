"""The decision log (persistence/decisions.py), LoggedDecisionModel (core/decisions.py) and
--list-decisions. No network: a scripted FakeDecisionModel stands in for the provider."""
import contextlib
import dataclasses
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import real_data_guard
from langchain_core.decisions import BaseDecisionModel, ClassifierResponse, Noul

from deep_agents_demo.config import ChatSettings, DeciderSettings, MemorySettings, Paths, Settings
from deep_agents_demo.ui.cli import commands
from deep_agents_demo.ui.cli import main as cli

KEY = "nvapi-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
CONFIGURED = "perplexity-ai/pplx-decider-v1.3"
ECHOED = "pplx-decider-v1.3"


def setUpModule():
    real_data_guard.install()


def response(*names, usage=True):
    body = {"model": ECHOED, "answers": {name: {"type": "noul", "noul": 0.25} for name in names}}
    if usage:
        body["usage"] = {"input_tokens": 120, "output_tokens": 7}
    return ClassifierResponse.model_validate(body)


class FakeDecisionModel(BaseDecisionModel):
    """Answers every question 0.25; records what it was asked; can be told to fail."""
    model: str = CONFIGURED
    calls: list = []
    failure: object = None

    @property
    def _provider(self) -> str:
        return "fake"

    def _classify(self, state, questions):
        self.calls.append((state, dict(questions)))
        if self.failure:
            raise self.failure
        return response(*questions)


def asks(*names):
    return {"questions": {name: Noul(instructions=f"is it {name}?") for name in names}}


def logs():
    from deep_agents_demo.core.decisions import LoggedDecisionModel
    from deep_agents_demo.core.secrets import redact
    from deep_agents_demo.persistence.decisions import DecisionLog
    return LoggedDecisionModel, DecisionLog, redact


class LogCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "decisions.sqlite"
        self.Logged, self.Log, self.redact = logs()
        self.log = self.Log(self.path, redact=self.redact)
        self.addCleanup(self.log.close)
        self.warnings = []
        self.fake = FakeDecisionModel(calls=[])
        self.model = self.Logged(self.fake, self.log, notify=self.warnings.append)

    def ask(self, state, *names, config=None):
        return self.model.invoke({"state": state, **asks(*(names or ("q",)))}, config)

    def rows(self, user="unknown", limit=50):
        return self.log.recent(user, limit)

    def dump(self):
        """Every byte of the database file, as text."""
        self.log.db.commit()
        return self.path.read_bytes().decode("latin-1")


class StateTests(LogCase):
    def test_a_key_in_the_state_is_redacted_in_the_row_and_the_file(self):
        self.ask(f"my key is {KEY} ok")
        row = self.rows()[0]
        self.assertNotIn(KEY, row.state)
        self.assertIn("[REDACTED]", row.state)
        self.assertNotIn("ABCDEFGHIJ", self.dump())

    def test_a_long_state_is_stored_as_500_characters(self):
        self.ask("x" * 2000)
        row = self.rows()[0]
        self.assertEqual(len(row.state), 500)
        self.assertEqual(row.state_hash, hashlib.sha256(("x" * 2000).encode()).hexdigest())

    def test_a_key_crossing_character_500_is_fully_redacted_not_partly_stored(self):
        self.ask("a" * 480 + " " + KEY + " tail")
        text = self.rows()[0].state
        self.assertNotIn("nvapi", text)
        self.assertNotIn("ABCDEF", text)
        self.assertTrue(text.endswith("[REDACTED]") or "[REDACTED]" in text)
        self.assertNotIn("nvapi", self.dump())

    def test_a_dict_state_is_hashed_from_canonical_json_and_stored_as_redacted_json(self):
        self.ask({"b": 1, "a": f"key {KEY}"})
        row = self.rows()[0]
        canonical = json.dumps({"b": 1, "a": f"key {KEY}"}, sort_keys=True, default=str)
        self.assertEqual(row.state_hash, hashlib.sha256(canonical.encode()).hexdigest())
        self.assertNotIn(KEY, row.state)
        self.assertEqual(json.loads(row.state), {"a": "key [REDACTED]", "b": 1})

    def test_key_order_does_not_change_the_hash_and_a_list_state_works(self):
        self.ask({"a": 1, "b": 2})
        self.ask({"b": 2, "a": 1})
        self.ask([1, "two"])
        rows = self.rows()
        self.assertEqual(rows[1].state_hash, rows[2].state_hash)
        self.assertEqual(json.loads(rows[0].state), [1, "two"])

    def test_the_hash_is_of_the_full_text_even_when_it_holds_a_key(self):
        self.ask(f"k {KEY}")
        self.assertEqual(self.rows()[0].state_hash, hashlib.sha256(f"k {KEY}".encode()).hexdigest())

    def test_redact_is_the_injected_function(self):
        path = Path(self.tmp.name) / "other.sqlite"
        log = self.Log(path, redact=lambda text: text.replace("secret", "###"))
        self.addCleanup(log.close)
        Logged = self.Logged
        Logged(self.fake, log).invoke({"state": "a secret", **asks("q")})
        self.assertEqual(log.recent("unknown", 1)[0].state, "a ###")


class RowTests(LogCase):
    def test_three_questions_make_three_rows_with_one_hash_and_latency(self):
        self.ask("hello", "a", "b", "c")
        rows = self.rows()
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({r.state_hash for r in rows}), 1)
        self.assertEqual(len({r.latency_ms for r in rows}), 1)
        self.assertEqual({r.question.split(":")[0] for r in rows}, {"a", "b", "c"})
        self.assertIn("is it a?", [r.question for r in rows if r.question.startswith("a")][0])

    def test_the_metadata_gives_the_source_and_user(self):
        self.ask("hi", config={"metadata": {"decision_source": "pipeline:p/n", "decision_user": "alice"}})
        row = self.rows("alice")[0]
        self.assertEqual((row.source, row.user), ("pipeline:p/n", "alice"))
        self.assertEqual(self.rows("bob"), [])

    def test_model_provider_tokens_and_the_answer(self):
        self.ask("hi")
        row = self.rows()[0]
        self.assertEqual(row.model, CONFIGURED)          # the configured name, not the echoed one
        self.assertEqual(row.provider, "fake")
        self.assertEqual((row.input_tokens, row.output_tokens), (120, 7))
        self.assertIn(ECHOED, row.answer_json)
        self.assertEqual(json.loads(row.answer_json)["answer"]["noul"], 0.25)
        self.assertIsNone(row.threshold)
        self.assertIsNone(row.outcome)
        self.assertGreater(row.at, 0)

    def test_no_usage_means_zero_tokens(self):
        self.fake.calls = []
        with patch.object(FakeDecisionModel, "_classify", lambda s, st, q: response(*q, usage=False)):
            self.ask("hi")
        self.assertEqual((self.rows()[0].input_tokens, self.rows()[0].output_tokens), (0, 0))

    def test_the_wrapper_answers_as_the_inner_model_does(self):
        out = self.ask("hi", "a")
        self.assertEqual(out.nouls["a"].noul, 0.25)
        self.assertEqual(self.model.model, CONFIGURED)
        self.assertEqual(self.model._provider, "fake")
        self.assertEqual(len(self.fake.calls), 1)  # one call to the provider

    def test_recent_is_newest_first_limited_and_per_user(self):
        for text in ("one", "two", "three"):
            self.ask(text, config={"metadata": {"decision_user": "alice"}})
        self.ask("bobs", config={"metadata": {"decision_user": "bob"}})
        self.assertEqual([r.state for r in self.rows("alice", 2)], ["three", "two"])
        self.assertEqual([r.state for r in self.rows("bob")], ["bobs"])

    def test_an_inner_failure_propagates_and_writes_no_row(self):
        self.fake.failure = ValueError("down")
        with self.assertRaises(ValueError):
            self.ask("hi")
        self.assertEqual(self.rows(), [])

    def test_the_question_text_is_redacted_and_cut(self):
        self.model.invoke({"state": "s", "questions": {"q": Noul(instructions=f"use {KEY} " + "z" * 900)}})
        text = self.rows()[0].question
        self.assertNotIn("nvapi", text)
        self.assertLessEqual(len(text), 500)


class CallTests(LogCase):
    def test_tokens_are_stored_once_per_call_and_the_rows_share_a_call_id(self):
        self.ask("hello", "a", "b", "c")
        rows = self.rows()
        self.assertEqual(len({r.call_id for r in rows}), 1)
        self.assertTrue(rows[0].call_id)
        with self.log.lock:
            total = self.log.db.execute("SELECT SUM(input_tokens), SUM(output_tokens) FROM decisions").fetchone()
        self.assertEqual(total, (120, 7))  # the call's real usage, not 3 times it
        self.assertEqual(sorted(r.input_tokens is None for r in rows), [False, True, True])

    def test_two_calls_get_different_call_ids(self):
        self.ask("one", "a", "b")
        self.ask("two", "a", "b")
        self.assertEqual(len({r.call_id for r in self.rows()}), 2)

    def test_an_old_schema_database_is_migrated_and_keeps_its_rows(self):
        old = Path(self.tmp.name) / "old.sqlite"
        import sqlite3
        db = sqlite3.connect(str(old))
        db.executescript("""CREATE TABLE decisions (at REAL NOT NULL, user TEXT NOT NULL, source TEXT NOT NULL,
            provider TEXT NOT NULL, model TEXT NOT NULL, question TEXT NOT NULL, state_hash TEXT NOT NULL,
            state TEXT NOT NULL, answer_json TEXT NOT NULL, threshold REAL, outcome TEXT,
            latency_ms INTEGER NOT NULL, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL);
            INSERT INTO decisions VALUES (1.0,'alice','s','p','m','q','h','st','{}',NULL,NULL,5,10,2);""")
        db.commit()
        db.close()
        log = self.Log(old, redact=self.redact)
        self.addCleanup(log.close)
        self.assertEqual(log.recent("alice")[0].input_tokens, 10)
        Logged = self.Logged
        Logged(self.fake, log).invoke({"state": "x", **asks("a", "b")},
                                      {"metadata": {"decision_user": "alice"}})
        rows = log.recent("alice")
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({r.call_id for r in rows}), 2)  # the old row has its own id

    def test_reopening_a_current_database_changes_nothing(self):
        self.ask("hi")
        self.log.close()
        again = self.Log(self.path, redact=self.redact)
        self.addCleanup(again.close)
        self.assertEqual(len(again.recent("unknown")), 1)


class EveryColumnRedactedTests(LogCase):
    def test_a_key_in_the_source_user_and_answer_never_reaches_the_file(self):
        class Leaky(FakeDecisionModel):
            def _classify(self, state, questions):
                return ClassifierResponse.model_validate({
                    "model": ECHOED, "request_id": f"req {KEY}",
                    "answers": {name: {"type": "noul", "noul": 0.5} for name in questions}})
        model = self.Logged(Leaky(calls=[]), self.log, notify=self.warnings.append)
        model.invoke({"state": "s", **asks("q")},
                     {"metadata": {"decision_source": f"pipeline:{KEY}/n", "decision_user": "alice"}})
        self.assertNotIn("ABCDEFGHIJ", self.dump())
        with self.log.lock:
            user, source = self.log.db.execute("SELECT user, source FROM decisions").fetchone()
        self.assertEqual(user, "alice")  # the user name is stored exactly, never redacted
        self.assertIn("[REDACTED]", source)
        row = self.log.recent(user)[0]
        self.assertIn("[REDACTED]", row.answer_json)
        self.assertEqual(json.loads(row.answer_json)["answer"]["noul"], 0.5)  # still JSON

    def test_a_long_source_is_cut(self):
        self.ask("hi", config={"metadata": {"decision_source": "s" * 900, "decision_user": "u"}})
        row = self.log.recent("u")[0]
        self.assertEqual(len(row.source), 200)

    def test_a_users_rows_are_listed_for_that_user_only(self):
        long_1, long_2 = "sk-" + "a" * 20 + "1", "sk-" + "a" * 20 + "2"  # names a redactor would take for keys and merge
        for user in (long_1, long_2, long_1):
            self.ask("hi", config={"metadata": {"decision_source": "s", "decision_user": user}})
        self.assertEqual(len(self.log.recent(long_1)), 2)
        self.assertEqual(len(self.log.recent(long_2)), 1)
        self.assertEqual({r.user for r in self.log.recent(long_1)}, {long_1})


class NotifyTests(LogCase):
    def test_a_notifier_that_raises_never_breaks_the_decision(self):
        def boom(message):
            raise RuntimeError("ui gone")
        model = self.Logged(self.fake, self.log, notify=boom)
        self.log.db.close()
        self.assertEqual(model.invoke({"state": "s", **asks("a")}).nouls["a"].noul, 0.25)


class FailureAndThreadTests(LogCase):
    def test_a_broken_log_never_breaks_the_decision_and_warns_once(self):
        self.log.db.close()
        out = self.ask("hi", "a")
        self.assertEqual(out.nouls["a"].noul, 0.25)
        self.ask("again", "a")
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("decision log", self.warnings[0].lower())
        self.assertNotIn(KEY, self.warnings[0])

    def test_two_threads_logging_at_once_both_write(self):
        def go(name):
            for i in range(10):
                self.ask(f"{name}{i}", config={"metadata": {"decision_user": name}})
        threads = [threading.Thread(target=go, args=(n,)) for n in ("t1", "t2")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((len(self.rows("t1")), len(self.rows("t2"))), (10, 10))
        self.assertEqual(self.warnings, [])


def make_settings(root: Path, **decider) -> Settings:
    return Settings(
        chat=ChatSettings(api_key="chat-key", model="m", base_url="https://integrate.api.nvidia.com/v1"),
        decider=DeciderSettings(**decider), rag_enabled=False, memory=MemorySettings(enabled=False),
        paths=Paths(data=root / "data", workspace=root / "ws", checkpoints=root / "data" / "cp.sqlite"))


class ResourcesTests(unittest.TestCase):
    def test_on_wraps_the_decider_and_opens_the_log(self):
        from deep_agents_demo.core.decisions import LoggedDecisionModel
        from deep_agents_demo.providers.decisions import HttpDecisionModel
        from deep_agents_demo.startup.resources import Resources
        from deep_agents_demo.startup.workspace import prepare_workspace
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp), enabled=True, api_key="k-" + "x" * 30)
            prepare_workspace(settings)
            with Resources.open(settings) as resources:
                self.assertIsInstance(resources.decider, LoggedDecisionModel)
                self.assertIsInstance(resources.decider.inner, HttpDecisionModel)
                self.assertTrue((settings.paths.data / "decisions.sqlite").exists())
                self.assertNotIn("x" * 30, repr(resources))

    def test_off_means_no_decider_and_no_log_file(self):
        from deep_agents_demo.startup.resources import Resources
        from deep_agents_demo.startup.workspace import prepare_workspace
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(Path(tmp))
            prepare_workspace(settings)
            with Resources.open(settings) as resources:
                self.assertIsNone(resources.decider)
            self.assertFalse((settings.paths.data / "decisions.sqlite").exists())


class ListDecisionsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        data = Path(self.tmp.name) / "data"
        data.mkdir()
        self.settings = dataclasses.replace(Settings.from_env({}), paths=Paths(data=data))
        Logged, Log, redact = logs()
        log = Log(data / "decisions.sqlite", redact=redact)
        model = Logged(FakeDecisionModel(calls=[]), log)
        for user, state in (("alice", "first"), ("alice", "second"), ("alice", "third"), ("bob", "bobs one")):
            model.invoke({"state": state, **asks("q")},
                         {"metadata": {"decision_user": user, "decision_source": f"pipeline:p/{state[:3]}"}})
        log.close()

    def plain(self, user, limit):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            commands.list_decisions(self.settings, user, limit)
        return out.getvalue()

    def test_parse_defaults_to_20_and_takes_a_count(self):
        self.assertEqual(cli.parse_args(["--list-decisions"])[1].list_decisions, 20)
        self.assertEqual(cli.parse_args(["--list-decisions", "2"])[1].list_decisions, 2)
        self.assertIsNone(cli.parse_args([])[1].list_decisions)

    def test_two_rows_newest_first(self):
        text = self.plain("alice", 2)
        self.assertIn("third", text)
        self.assertIn("second", text)
        self.assertNotIn("first", text)
        self.assertLess(text.index("third"), text.index("second"))
        self.assertIn("pipeline:p/thi", text)

    def test_only_the_users_rows(self):
        text = self.plain("bob", 20)
        self.assertIn("bobs one", text)
        self.assertNotIn("first", text)

    def test_none_says_so(self):
        self.assertIn("No decisions yet", self.plain("carol", 20))

    def test_a_limit_below_one_is_a_usage_error(self):
        with self.assertRaisesRegex(commands.UsageError, "at least 1"):
            commands.list_decisions(self.settings, "alice", 0)

    def test_dispatch_runs_it_before_the_chat_check_and_never_opens_resources(self):
        settings = Settings.from_env({})  # no key: a chat would be refused
        with patch.object(cli, "commands") as cmds, patch.object(cli, "run_chat") as run:
            cmds.UsageError = commands.UsageError
            cli.dispatch(settings, cli.parse_args(["--list-decisions", "3", "--user", "bob"])[1])
        cmds.list_decisions.assert_called_once_with(settings, "bob", 3)
        run.assert_not_called()

    def test_the_command_opens_only_the_log(self):
        with patch("deep_agents_demo.startup.resources.Resources.open", side_effect=AssertionError("opened")):
            self.plain("alice", 1)

    def test_no_log_file_says_so_and_creates_nothing(self):
        fresh = Path(self.tmp.name) / "fresh"
        settings = dataclasses.replace(self.settings, paths=Paths(data=fresh))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            commands.list_decisions(settings, "alice", 5)
        self.assertIn("No decisions yet", out.getvalue())
        self.assertFalse(fresh.exists())

    def test_a_missing_data_folder_is_not_an_error(self):
        settings = dataclasses.replace(self.settings, paths=Paths(data=Path(self.tmp.name) / "fresh"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            commands.list_decisions(settings, "alice", 5)
        self.assertIn("No decisions yet", out.getvalue())


class LightImportTests(unittest.TestCase):
    def test_importing_the_cli_entry_does_not_load_the_log_or_the_core(self):
        code = ("import sys; import deep_agents_demo.ui.cli.main; "
                "print([m for m in sys.modules if m in ('deep_agents_demo.persistence.decisions', "
                "'deep_agents_demo.core.decisions', 'langchain_core.decisions')])")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
        self.assertEqual(out.strip(), "[]")


RAW = 0.9985325527807433  # a probability as a provider sends it: its 16 decimals pass the card check


class CardAndNumberTests(LogCase):
    def raw_choice(self, label="billing"):
        class Raw(FakeDecisionModel):
            def _classify(self, state, questions):
                return ClassifierResponse.model_validate({"model": ECHOED, "answers": {
                    name: {"type": "choice", "choice": label, "confidence": RAW,
                           "probabilities": {label: RAW, "other": 0.0015}} for name in questions}})
        model = self.Logged(Raw(calls=[]), self.log, notify=self.warnings.append)
        model.invoke({"state": "s", **asks("q")})
        return json.loads(self.rows()[0].answer_json)["answer"]

    def test_a_card_after_a_decimal_point_in_the_state_is_redacted(self):
        self.ask("ref v1.4111 1111 1111 1111 ok")
        row = self.rows()[0]
        self.assertIn("[REDACTED]", row.state)
        self.assertNotIn("1111", row.state)
        self.assertNotIn("4111 1111", self.dump())

    def test_a_probability_that_passes_the_card_check_stays_a_number(self):
        self.assertNotEqual(self.redact(repr(RAW)), repr(RAW))  # the plain redactor would take it
        answer = self.raw_choice()
        self.assertEqual(answer["probabilities"]["billing"], RAW)
        self.assertEqual(answer["confidence"], RAW)

    def test_a_card_in_an_answer_label_is_redacted_and_its_numbers_are_kept(self):
        answer = self.raw_choice(label="4111 1111 1111 1111")
        self.assertNotIn("4111 1111", self.dump())
        self.assertEqual(answer["choice"], "[REDACTED]")
        self.assertEqual(answer["probabilities"], {"[REDACTED]": RAW, "other": 0.0015})

    def test_a_card_written_as_a_whole_number_in_an_answer_is_redacted(self):
        class Whole(FakeDecisionModel):
            def _classify(self, state, questions):
                return ClassifierResponse.model_validate({"model": ECHOED, "answers": {
                    name: {"type": "score", "score": 1.0, "confidence": 0.5, "legend": {0: 4111111111111111, 1: "b"},
                           "probabilities": {0: 0.5, 1: 0.5}} for name in questions}})
        model = self.Logged(Whole(calls=[]), self.log, notify=self.warnings.append)
        model.invoke({"state": "s", **asks("q")})
        self.assertNotIn("4111111111111111", self.dump())
        self.assertEqual(json.loads(self.rows()[0].answer_json)["answer"]["probabilities"], {"0": 0.5, "1": 0.5})


if __name__ == "__main__":
    unittest.main()
