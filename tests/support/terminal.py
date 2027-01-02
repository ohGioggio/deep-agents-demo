"""A console that records, an event collector and an input box fed with keys."""
import io
import tempfile
import threading
import time
from pathlib import Path

from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from deep_agents_demo.ui.cli.richui.input_box import InputBox
from deep_agents_demo.ui.cli.richui.theme import make_console
from deep_agents_demo.ui.cli.session import COMMANDS


def console(width=100, force_terminal=False):
    return make_console(file=io.StringIO(), width=width, force_terminal=force_terminal, record=True)


class Collect:
    def __init__(self):
        self.events = []

    def emit(self, event):
        self.events.append(event)


def escape(char):
    code = ord(char)
    return f"\\x{code:02x}" if code < 256 else f"\\u{code:04x}" if code < 0x10000 else f"\\U{code:08x}"


def read_with(keys, history=None, chats=(), agents=(), pause=0.0, console=None, label="parks", cwd=None,
              dictation=None, output=None):
    """Type ``keys`` (a list of strings, with a pause between them) into an InputBox."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "history"
        if history:
            path.write_bytes("".join(f"\n# t\n+{line}\n" for line in history).encode("utf-8"))
        with create_pipe_input() as pipe, create_app_session(input=pipe, output=output or DummyOutput()):
            box = InputBox(COMMANDS, lambda: list(chats), lambda: list(agents), path, "parks",
                           cwd=cwd, console=console, dictation=dictation)
            # Only this box's thread may write to its pipe, and only while the box is open: on
            # Linux a closed pipe's descriptor is reused by the next test's pipe, so a late
            # write would land in another test's box.
            lock, done, fired = threading.Lock(), threading.Event(), threading.Event()

            def send(text):
                with lock:
                    if done.is_set():
                        return False
                    pipe.send_text(text)
                    return True

            def type_keys():
                time.sleep(0.3)
                for part in keys:
                    if callable(part):  # wait until it is true
                        while not part() and not done.is_set():
                            time.sleep(0.005)
                        continue
                    if not send(part):
                        return
                    time.sleep(pause)
                if not done.wait(3):  # never hang the suite: a stuck box ends with Ctrl+C
                    fired.set()
                    send("\x03")
            threading.Thread(target=type_keys, daemon=True).start()
            try:
                return box.read(label)
            except KeyboardInterrupt:
                if fired.is_set():  # a failure, not a reason to stop the whole suite
                    raise AssertionError(f"the box never returned for {keys!r}") from None
                raise
            finally:
                with lock:
                    done.set()
