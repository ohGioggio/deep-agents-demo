"""The speech program's wrapper: what it is given is given back, and its failures are readable."""
import importlib.util
import json
import struct
import threading
import time
import unittest

from deep_agents_demo.features.voice import VoiceError
from deep_agents_demo.features.voice.engine import SECOND, Engine, _Program


class Program:
    """Stands for the WebAssembly program: real bookkeeping of its memory, made-up words."""

    def __init__(self, code):
        if code == b"broken":
            raise RuntimeError("not wasm")
        self.held, self.data, self.next, self.freed, self.calls = {}, {}, 8, [], []
        self.answers, self.fail, self.inside, self.overlaps = [], None, 0, 0

    def call(self, name, *arguments):
        self.inside += 1
        self.overlaps += self.inside > 1
        try:
            return getattr(self, name)(*arguments)
        finally:
            self.inside -= 1

    def write(self, at, data):
        assert len(data) <= self.held[at]
        self.data[at] = data

    def read(self, at):
        return self.data[at].split(b"\0")[0]

    def alloc(self, size):
        self.next += size + 8
        self.held[self.next] = size
        return self.next

    def dealloc(self, at, size):
        assert self.held.pop(at) == size

    def load(self, pack, pack_size, _vad, vad_size, reason, room):
        assert (pack_size, vad_size, room) == (4, 3, 512)
        if self.data[pack] == b"bad!":
            self.data[reason] = b"wrong version\0"
            return 0
        return 7

    def _start(self, model, language, reason):
        assert model == 7
        if self.read(language) not in (b"it", b"en"):
            self.data[reason] = b"no such language\0"
            return 0
        self.pushed = 0
        return 9

    def file_new(self, model, language, beam, reason, room):
        return self._start(model, language, reason)

    def session_new(self, model, language, clock, beam, low_cpu, reason, room):
        assert (clock, beam, low_cpu) == (0, 0, 1)
        return self._start(model, language, reason)

    def _push(self, samples, count):
        if self.fail:
            raise self.fail
        assert len(self.data[samples]) == count * 4
        time.sleep(0.001)
        self.pushed += count

    def _json(self, value):
        self.data[1] = json.dumps(value).encode() + b"\0"
        return 1

    def file_push(self, file, samples, count):
        self._push(samples, count)

    def file_finish(self, file):
        self.answers = [[{"text": "Ciao,"}], [{"text": "mon"}, {"text": "do", "join": True}]] if self.pushed else []

    def file_next(self, file):
        return self._json(self.answers.pop(0)) if self.answers else 0

    def file_free(self, file):
        self.freed.append(file)

    session_free = file_free

    def session_push(self, session, samples, count):
        self._push(samples, count)
        return self._json([{"type": "partial", "open": [{"text": "una"}], "tail": [{"text": "ricerca"}]}]
                          if self.pushed <= 10 else
                          [{"type": "commit", "words": [{"text": "una"}, {"text": "riunione."}]}, {"type": "eou", "p": 1}])

    def session_finish(self, session):
        return self._json([{"type": "commit", "words": [{"text": "Bene."}]}])


def sound(count):
    return struct.pack(f"{count}f", *[0.1] * count)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(b"code", b"vad", b"pack", Program)
        self.program = self.engine._program

    def test_a_recording_becomes_text(self):
        self.assertEqual("Ciao, mondo", self.engine.transcribe(sound(SECOND * 6 // 4), "it"))
        self.assertEqual(SECOND * 6 // 4, self.program.pushed)
        self.assertEqual("", self.engine.transcribe(b"", "it"))

    def test_live_words_replace_each_other_until_they_are_final(self):
        live = self.engine.live("it")
        self.assertEqual("una ricerca", live.push(sound(10)))
        self.assertEqual("una riunione.", live.push(sound(10)))
        self.assertEqual("una riunione. Bene.", live.finish())
        live.close()
        live.close()
        self.assertEqual([9], self.program.freed)

    def test_memory_is_given_back(self):
        for _ in range(100):
            self.engine.transcribe(sound(10), "en")
            live = self.engine.live("en")
            live.push(sound(10))
            live.close()
        self.assertEqual({}, self.program.held)
        self.assertEqual(200, len(self.program.freed))

    def test_problems_are_readable_and_leave_no_memory(self):
        with self.assertRaisesRegex(VoiceError, "no such language"):
            self.engine.transcribe(sound(1), "xx")
        self.program.fail = RuntimeError("unreachable")
        with self.assertRaisesRegex(VoiceError, r"failed \(RuntimeError\)"):
            self.engine.transcribe(sound(1), "it")
        self.assertEqual({}, self.program.held)
        for code, pack, text in ((b"broken", b"pack", "can't start"), (b"code", b"bad!", "wrong version")):
            with self.subTest(text=text), self.assertRaisesRegex(VoiceError, text):
                Engine(code, b"vad", pack, Program)

    def test_a_dropped_recording_gives_the_engine_back_soon(self):
        asked = []

        def wanted():
            asked.append(self.engine.idle())
            return len(asked) < 3
        self.assertEqual("", self.engine.transcribe(sound(SECOND * 30), "it", wanted))
        self.assertLess(self.program.pushed, SECOND * 10 // 4 + 1)
        self.assertEqual([9], self.program.freed)
        self.assertEqual({}, self.program.held)

    def test_idle_says_whether_another_thread_is_in_it(self):
        self.assertTrue(self.engine.idle())
        seen = []
        with self.engine._lock:
            thread = threading.Thread(target=lambda: seen.append(self.engine.idle()))
            thread.start()
            thread.join()
        self.assertEqual([False], seen)

    def test_two_threads_wait_for_each_other(self):
        threads = [threading.Thread(target=self.engine.transcribe, args=(sound(SECOND * 5), "it")) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(0, self.program.overlaps)



@unittest.skipUnless(importlib.util.find_spec("wasmtime"), "the voice extra is not installed")
class ProgramTests(unittest.TestCase):
    """The real runner, with a tiny program."""

    def made(self, imports):
        import wasmtime
        return bytes(wasmtime.wat2wasm(f"""(module {imports} (memory (export "memory") 1)
            (func (export "tinyasr_add") (param i32 i32) (result i32) local.get 0 local.get 1 i32.add)
            (func (export "tinyasr_trap") unreachable))"""))

    CLOCK = '(import "env" "now" (func (result f64)))'

    def test_calls_and_memory(self):
        program = _Program(self.made(self.CLOCK))
        self.assertEqual(5, program.call("add", 2, 3))
        text = "è già".encode() * 2000
        program.write(100, text + b"\0")
        self.assertEqual(text, program.read(100))
        program.write(65530, b"abcdef")  # up to the last byte, without a zero
        self.assertEqual(b"abcdef", program.read(65530))
        with self.assertRaises(Exception):
            program.call("trap")

    def test_a_program_that_wants_more_than_a_clock_is_refused(self):
        for more in ('(import "wasi_snapshot_preview1" "fd_write" (func))', '(import "env" "other" (func))'):
            with self.assertRaisesRegex(VoiceError, "more than a clock"):
                _Program(self.made(self.CLOCK + more))


if __name__ == "__main__":
    unittest.main()
