"""One dictation, from F2 to its text, with a microphone and a recognizer made up."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from deep_agents_demo.config import Settings, SettingsError
from deep_agents_demo.features.voice import VoiceError
from deep_agents_demo.features.voice import dictation as module
from deep_agents_demo.features.voice.dictation import Dictation, clean
from deep_agents_demo.features.voice.microphone import Recorder
from tests.support.fake_voice import Microphone, Recognizer, dictation, until


class DictationTests(unittest.TestCase):
    def setUp(self):
        self.texts = []
        patch = mock.patch.object(module, "STEP", 0.005)
        patch.start()
        self.addCleanup(patch.stop)

    def deliver(self, text, wanted):
        self.texts.append((text, wanted()))

    def record(self, made, seen=lambda: True):
        made.press(self.deliver)
        until(lambda: made.state == "recording" and seen())

    def finish(self, made):
        made.press(self.deliver)
        until(lambda: not made.busy)

    def test_words_grow_while_speaking_and_are_written_at_the_end(self):
        made, microphone, recognizer = dictation(language="it")
        grown = []
        made.changed = lambda: grown.append(made.heard)
        self.record(made, lambda: made.heard == "ciao a tutti")
        self.assertIn("ciao", grown)
        self.assertEqual([], self.texts)
        self.finish(made)
        self.assertEqual([("ciao a tutti", True)], self.texts)
        self.assertEqual(["it"], recognizer.languages)
        self.assertEqual((0, 0, "", ""), (microphone.open, recognizer.live_open, made.heard, made.message))

    def test_cancel_drops_it_and_closes_the_microphone(self):
        made, microphone, recognizer = dictation()
        self.record(made, lambda: made.heard)
        made.cancel(wait=2)
        self.assertEqual((0, 0, False, ""), (microphone.open, recognizer.live_open, made.busy, made.heard))
        self.assertEqual([], self.texts)
        microphone.pieces = [0.5]
        self.record(made)  # and the next one works
        self.finish(made)
        self.assertEqual(1, len(self.texts))

    def test_cancel_while_writing(self):
        recognizer = Recognizer()
        made, microphone, _ = dictation(recognizer=recognizer)
        gate = module.threading.Event()
        recognizer.finish = lambda: gate.wait(5) and "late"
        self.record(made, lambda: made.heard)
        made.press(self.deliver)
        self.assertEqual("writing", made.state)
        thread = made._take.thread
        made.cancel()
        gate.set()
        thread.join(5)
        self.assertEqual([], self.texts)
        self.assertEqual("ready", made.state)

    def test_a_busy_engine_never_holds_the_microphone(self):
        made, microphone, recognizer = dictation()
        recognizer.idle = lambda: False  # an earlier recording is still ending
        self.record(made, lambda: microphone.total > 1)
        self.assertEqual([], recognizer.languages)
        made.cancel(wait=1)
        self.assertEqual(0, microphone.open)
        microphone.pieces = [0.5]
        self.record(made)
        self.finish(made)
        self.assertEqual([("ciao a tutti", True)], self.texts)

    def test_f2_and_esc_stop_listening_at_once(self):
        for stop in ("press", "cancel"):
            made, microphone, recognizer = dictation()
            gate = module.threading.Event()
            recognizer.push = lambda samples, gate=gate: gate.wait(5) and "a"
            self.record(made, lambda recognizer=recognizer: recognizer.languages)
            made.press(self.deliver) if stop == "press" else made.cancel()
            self.assertEqual(1, microphone.muted)  # also while the engine is at work
            gate.set()
            until(lambda microphone=microphone: not microphone.open)

    def test_the_limit_ends_a_recording_and_keeps_its_text(self):
        made, microphone, _ = dictation(Microphone(pieces=(60, 61)))
        made.press(self.deliver)
        until(lambda: self.texts and not made.busy)
        self.assertIn("2 minutes", made.message)
        self.assertEqual(0, microphone.open)

    def test_an_unplugged_microphone_keeps_what_was_said(self):
        made, microphone, _ = dictation(Microphone(pieces=(0.5,), then=0))
        with mock.patch.object(module, "SILENT", 0.05):
            made.press(self.deliver)
            until(lambda: self.texts and not made.busy)
        self.assertEqual("the microphone stopped", made.message)

    def test_a_slow_computer_gets_the_text_at_the_end(self):
        slow = Recognizer(words="a b c d e f", whole="the whole text", delay=0.02)
        made, _, _ = dictation(Microphone(pieces=(0.5,) * 4, then=0.5), slow)
        with mock.patch.object(module, "BEHIND", 0.01):
            self.record(made)
            until(lambda: slow.languages and not slow.live_open)
            self.assertEqual("", made.heard)
            self.finish(made)
        self.assertEqual([("the whole text", True)], self.texts)

    def test_f2_with_much_left_to_hear_takes_the_quicker_way(self):
        gate = module.threading.Event()
        slow = Recognizer(words="a b c", whole="the whole text")
        slow.push = lambda samples: gate.wait(5) and "a"
        made, _, _ = dictation(Microphone(pieces=(0.5, 6.0)), slow)
        self.record(made, lambda: slow.languages)
        made.press(self.deliver)
        gate.set()
        until(lambda: not made.busy)
        self.assertEqual([("the whole text", True)], self.texts)
        self.assertEqual(0, slow.live_open)

    def test_f2_twice_at_once_still_writes(self):
        made, _, recognizer = dictation(Microphone(pieces=(0.5,)))
        made.press(self.deliver)
        made.press(self.deliver)
        made.press(self.deliver)  # one more while it writes: nothing
        until(lambda: not made.busy)
        self.assertEqual(1, len(self.texts))
        self.assertEqual(1, recognizer.whole_calls)

    def test_f2_before_a_word_was_said(self):
        made, _, _ = dictation(Microphone(pieces=(), then=0), Recognizer(words=""))
        made.press(self.deliver)
        made.press(self.deliver)
        until(lambda: not made.busy)
        self.assertIn("nothing heard", made.message)

    def test_problems_are_one_line_and_the_next_press_works(self):
        cases = ((Microphone(error=VoiceError("no microphone found")), None, "no microphone found"),
                 (Microphone(error=ZeroDivisionError()), None, "dictation failed"),
                 (None, Recognizer(error=VoiceError("the speech program failed")), "the speech program failed"),
                 (Microphone(), Recognizer(words=""), "nothing heard (listening for EN)"),
                 (Microphone(sample=bytes(4)), Recognizer(words=""), "only silence"))
        for microphone, recognizer, said in cases:
            with self.subTest(said):
                made, microphone, recognizer = dictation(microphone, recognizer)
                made.press(self.deliver)
                if said.startswith(("nothing", "only")):
                    until(lambda: microphone.total >= 1)
                    made.press(self.deliver)
                until(lambda: not made.busy)
                self.assertIn(said, made.message)
                self.assertEqual((0, 0), (microphone.open, recognizer.live_open))
                microphone.error = recognizer.error = None
                made.press(self.deliver)
                self.assertEqual("", made.message)
                made.cancel(wait=2)
        self.assertEqual([], self.texts)

    def test_without_the_packages_or_the_files_f2_says_what_to_run(self):
        with tempfile.TemporaryDirectory() as folder:
            for there, command in ((False, "uv sync --locked --extra voice"), (True, "--setup-voice")):
                made = Dictation(Path(folder), is_installed=lambda there=there: there)
                made.press(self.deliver)
                self.assertFalse(made.busy)
                self.assertIn(command, made.message)

    def test_f3_changes_the_language_between_recordings_only(self):
        made, _, _ = dictation()
        made.switch()
        self.assertEqual("it", made.language)
        self.record(made)
        made.switch()
        self.assertEqual("it", made.language)
        made.cancel(wait=2)
        made.switch()
        self.assertEqual("en", made.language)

    def test_the_text_is_one_clean_line(self):
        self.assertEqual("uno due tre", clean(" uno\n\ndue\x1b\t tre\u202e "))

    def test_the_setting(self):
        base = {"OPENAI_API_KEY": "k", "AGENT_MODEL": "m"}
        self.assertEqual("en", Settings.from_env(base).voice.language)
        self.assertEqual("it", Settings.from_env({**base, "VOICE_LANGUAGE": "it"}).voice.language)
        with self.assertRaisesRegex(SettingsError, "VOICE_LANGUAGE"):
            Settings.from_env({**base, "VOICE_LANGUAGE": "xx"})


class RecorderTests(unittest.TestCase):
    def sound(self, devices=1, error=None):
        fake = types.ModuleType("sounddevice")
        fake.PortAudioError = type("PortAudioError", (Exception,), {})
        fake.query_devices = lambda: [{"max_input_channels": devices}]
        fake.stream = mock.Mock()
        if error:
            fake.stream.start.side_effect = fake.PortAudioError("busy")
        fake.RawInputStream = mock.Mock(return_value=fake.stream)
        return fake

    def test_sound_is_taken_once_and_the_stream_closed(self):
        fake = self.sound()
        with mock.patch.dict(sys.modules, sounddevice=fake):
            recorder = Recorder()
            recorder.start()
        values = fake.RawInputStream.call_args.kwargs
        self.assertEqual((16000, 1, "float32"), (values["samplerate"], values["channels"], values["dtype"]))
        buffer = bytearray(b"\1" * 32000)
        values["callback"](buffer, 8000, None, None)
        buffer[:] = bytes(32000)  # PortAudio uses it again
        recorder.mute()
        values["callback"](buffer, 8000, None, None)
        self.assertEqual(0.5, recorder.seconds)
        self.assertEqual((b"\1" * 32000, b""), (recorder.take(), recorder.take()))
        recorder.stop()
        recorder.stop()
        fake.stream.close.assert_called_once()

    def test_what_can_go_wrong(self):
        for fake, said in ((self.sound(devices=0), "no microphone"), (self.sound(error=True), "can't be opened"),
                           (None, "not installed")):
            with self.subTest(said), mock.patch.dict(sys.modules, sounddevice=fake), \
                    self.assertRaisesRegex(VoiceError, said):
                Recorder().start()


if __name__ == "__main__":
    unittest.main()
