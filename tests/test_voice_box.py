"""Dictation in the input box, with real key presses."""
import io
import unittest
from unittest import mock

from prompt_toolkit.data_structures import Size
from prompt_toolkit.output.vt100 import Vt100_Output

from deep_agents_demo.features.voice import dictation as module
from deep_agents_demo.ui.cli.richui.voice_keys import above, heard_rows, status
from tests.support.fake_voice import Microphone, Recognizer, VoiceError, dictation
from tests.support.terminal import read_with

F2, F3, ESC, ENTER, LEFT = "\x1bOQ", "\x1bOR", "\x1b", "\r", "\x1b[D"


class BoxTests(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(module, "STEP", 0.005)
        patch.start()
        self.addCleanup(patch.stop)

    def typed(self, *keys, made=None, words="ciao a tutti", columns=80, **values):
        self.made, self.microphone, self.recognizer = made or dictation(recognizer=Recognizer(words=words))
        screen = io.StringIO()
        output = Vt100_Output(screen, lambda: Size(rows=30, columns=columns), term="xterm")
        line = read_with(list(keys), dictation=self.made, output=output, pause=0.15, **values)
        self.screen = screen.getvalue()
        self.assertEqual((0, False), (self.microphone.open, self.made.busy), "nothing is left running")
        return line

    def heard(self):
        return self.made.heard == " ".join(self.recognizer.words)

    def idle(self):
        return not self.made.busy

    def test_spoken_words_are_typed_at_the_cursor_and_wait_for_enter(self):
        self.assertEqual("prima ciao a tutti dopo", self.typed(
            "primadopo", LEFT * 4, F2, self.heard, F2, self.idle, ENTER))
        self.assertIn("F2 stop", self.screen)
        self.assertIn("ciao a tutti", self.screen)

    def test_enter_waits_for_the_recording_to_end(self):
        self.assertEqual("ciao a tutti ok", self.typed(F2, self.heard, ENTER, F2, self.idle, " ok", ENTER))

    def test_no_other_key_sends_half_a_message(self):
        for key in ("\x1b\r", "\x0f", "\n"):  # Alt+Enter, Ctrl+O, Ctrl+J
            with self.subTest(key=key):
                line = self.typed("half", F2, self.heard, key, lambda: True, " more", ESC, self.idle, "", ENTER)
                self.assertEqual("half more", line)

    def test_esc_drops_it_even_with_a_menu_open(self):
        self.assertEqual("/hel", self.typed("/hel", F2, self.heard, ESC, self.idle, ESC, ENTER))

    def test_typing_goes_on_while_speaking(self):
        self.assertEqual("sì, ciao a tutti", self.typed(F2, self.heard, "sì,", F2, self.idle, ENTER))

    def test_a_spoken_slash_starts_no_command(self):
        self.assertEqual("  help me", self.typed("  ", F2, self.heard, F2, self.idle, ENTER, words="/ /help me"))

    def test_f3_and_the_language_in_the_frame(self):
        self.assertEqual("x", self.typed(F3, "x", ENTER))
        self.assertEqual("it", self.made.language)
        self.assertIn("IT", self.screen)

    def test_ctrl_c_closes_the_microphone(self):
        with self.assertRaises(KeyboardInterrupt):
            self.typed(F2, self.heard, "\x03")
        self.made.cancel(wait=2)
        self.assertEqual((1, 0), (self.microphone.opened, self.microphone.open))

    def test_a_problem_is_shown_until_the_next_key(self):
        made = dictation(Microphone(error=VoiceError("no microphone found")))
        self.assertEqual("x", self.typed(F2, self.idle, "x", ENTER, made=made, columns=59))  # only changes are drawn
        self.assertIn("no microphone found", self.screen)
        self.assertEqual("", self.made.message)

    def test_without_dictation_the_keys_do_nothing(self):
        self.assertEqual("x", read_with([F2, F3, "x", ENTER], pause=0.05))


class FrameTests(unittest.TestCase):
    def test_the_line_for_each_state(self):
        made, _, _ = dictation(language="it")
        self.assertEqual("", status(None, 100))
        self.assertEqual("F2 speak · IT · F3 language", status(made, 60))
        self.assertEqual("", status(made, 59))
        made.state, made.seconds = "recording", 67.0
        self.assertEqual("● 1:07 · IT · F2 stop · Esc cancel", status(made, 40))
        made.state, made.message = "ready", "the voice files are missing: run this command"
        self.assertEqual(("the voice files are missing: run this command", []), (status(made, 51), above(made, 51)))
        self.assertEqual("", status(made, 50))
        self.assertEqual(made.message, " ".join(above(made, 30)))
        made.state, made.message, made.installed = "ready", "voice is not installed", False
        self.assertEqual("voice is not installed", status(made, 40))
        made.message = ""
        self.assertEqual("", status(made, 100))

    def test_grey_rows_show_the_newest_words(self):
        self.assertEqual(["uno due", "tre"], heard_rows("uno due tre", 7))
        self.assertEqual(["c", "d", "e"], heard_rows("a b c d e", 1))
        self.assertEqual(["abc", "def", "g h"], heard_rows("abcdefg h", 3))
        self.assertEqual(([], []), (heard_rows("", 10), heard_rows("日本", 1)))


if __name__ == "__main__":
    unittest.main()
