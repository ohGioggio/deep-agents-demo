"""python tools/run_tests.py [-j N] [test_a.py ...]: run the test files in parallel (default: all).

A few processes share the files, and each loads the libraries once. A file that doesn't pass is run
again by itself, because some tests measure time and a busy computer can slow them down: the second
result counts, and the summary names the file. Every test runs under tests/real_data_guard.py.
Exit code: 0 when every file passes, else 1.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"
FILE_LIMIT = 300  # seconds for one file


def worker() -> None:
    """Read file names from stdin, one a line; answer each with one line of JSON on stdout."""
    names, answers = os.fdopen(os.dup(0), encoding="utf-8"), os.fdopen(os.dup(1), "w", encoding="utf-8")
    # What a test reads or prints must not mix with the answers. Files, not os.devnull: on Windows that
    # says it is a terminal, and prompt_toolkit then looks for a console.
    empty, printed = tempfile.TemporaryFile(), tempfile.TemporaryFile()
    os.dup2(empty.fileno(), 0)
    os.dup2(printed.fileno(), 1)
    os.dup2(printed.fileno(), 2)
    sys.path[:0] = [str(TESTS), str(ROOT)]
    import real_data_guard

    real_data_guard.install()
    while name := names.readline().strip():
        before, environ, path = len(real_data_guard.HITS), dict(os.environ), list(sys.path)
        output = io.StringIO()
        suite = unittest.TestLoader().discover(str(TESTS), pattern=name)
        result = unittest.TextTestRunner(output, verbosity=1).run(suite)
        os.chdir(ROOT)
        os.environ.clear()
        os.environ.update(environ)
        sys.path[:] = path
        ok = result.wasSuccessful() and result.testsRun > 0 and len(real_data_guard.HITS) == before
        answers.write(json.dumps({"ok": ok, "tests": result.testsRun, "skipped": len(result.skipped),
                                  "output": "" if ok else output.getvalue()}) + "\n")
        answers.flush()


def alone(name: str) -> dict:
    """The file in its own process."""
    try:
        done = subprocess.run([sys.executable, str(TESTS / "guarded.py"), name], cwd=ROOT, timeout=FILE_LIMIT,
                              input=b"", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        code, output = done.returncode, done.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as error:
        code, output = 1, (error.stdout or b"").decode("utf-8", "replace") + f"\nStopped after {FILE_LIMIT} s."
    ran, skipped = re.findall(r"^Ran (\d+) test", output, re.M), re.findall(r"skipped=(\d+)", output)
    tests = int(ran[-1]) if ran else 0
    return {"ok": code == 0 and tests > 0, "tests": tests, "skipped": int(skipped[-1]) if skipped else 0,
            "output": output}


class Run:
    def __init__(self, names: list[str]):
        self.waiting: queue.SimpleQueue[str] = queue.SimpleQueue()
        for name in names:
            self.waiting.put(name)
        self.results: dict[str, dict] = {}
        self.again: dict[str, str] = {}  # file -> why it is run again
        self.lock = threading.Lock()

    def say(self, name: str, result: dict, seconds: float, note: str = "") -> None:
        with self.lock:
            self.results[name] = result
            print(f"{'ok  ' if result['ok'] else 'FAIL'} {name}: {result['tests']} tests, {seconds:.1f} s{note}",
                  flush=True)

    def feed(self) -> None:
        """Give one worker file after file; a worker that dies or hangs is replaced."""
        process = None
        while True:
            try:
                name = self.waiting.get_nowait()
            except queue.Empty:
                break
            if process is None:
                process = subprocess.Popen([sys.executable, __file__, "--worker"], cwd=ROOT, stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8")
            started, limit = time.monotonic(), threading.Timer(FILE_LIMIT, process.kill)
            limit.start()
            try:
                process.stdin.write(name + "\n")
                process.stdin.flush()
                result = json.loads(process.stdout.readline())
            except (OSError, ValueError):
                result = {"ok": False, "output": "The test process died or took too long."}
                process.kill()
                process.wait()
                process = None
            finally:
                limit.cancel()
            if result["ok"]:
                self.say(name, result, time.monotonic() - started)
            else:
                self.again[name] = result["output"]
        if process is not None:
            process.stdin.close()
            process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="file names in tests/ (default: all)")
    parser.add_argument("-j", type=int, metavar="N", default=min(os.cpu_count() or 1, 4),
                        help="processes at the same time (default: one per core, at most 4)")
    options = parser.parse_args()
    names = list(dict.fromkeys(Path(f).name for f in options.files)) or [p.name for p in TESTS.glob("test_*.py")]
    if missing := [n for n in names if not (TESTS / n).is_file()]:
        parser.error(f"not in tests/: {', '.join(missing)}")
    # The slowest file first, then the biggest: a long one started last would keep the others waiting.
    names.sort(key=lambda n: (n != "test_reply_stop.py", -(TESTS / n).stat().st_size))
    started, run = time.monotonic(), Run(names)
    threads = [threading.Thread(target=run.feed) for _ in range(max(1, min(options.j, len(names))))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for name, first in sorted(run.again.items()):
        began = time.monotonic()
        result = alone(name)
        run.say(name, result, time.monotonic() - began, " (second run, by itself)")
        print(f"--- {name}, first run\n{first}", *([] if result["ok"] else [f"--- second run\n{result['output']}"]),
              sep="\n", flush=True)
    failed = sorted(n for n in names if not run.results.get(n, {}).get("ok"))
    done = run.results.values()
    print(f"\n{sum(r['tests'] for r in done)} tests in {len(names)} files, {sum(r['skipped'] for r in done)} skipped, "
          f"{time.monotonic() - started:.0f} s")
    if second := sorted(set(run.again) - set(failed)):
        print("Passed only on the second run:", ", ".join(second))
    print("FAILED: " + ", ".join(failed) if failed else "All passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        raise SystemExit(main())
