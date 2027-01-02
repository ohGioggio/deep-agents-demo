"""Stands in for llama-server in tests: same options, health check, key and answers, no model.
FAKE_MODE in the model file's text: ok, slow (ready after 1 s), broken (ends while loading), once (ends after one answer)."""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

args = sys.argv[1:]
if "--list-devices" in args:
    print("Available devices:\n  (none)")
    sys.exit()
model = Path(args[args.index("-m") + 1])
mode, began = model.read_text().strip(), time.monotonic()
if mode == "broken":
    print("error: this is not a model")
    sys.exit(1)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(503 if mode == "slow" and time.monotonic() - began < 1 else 200, {})

    def do_POST(self):
        if self.headers["Authorization"] != f"Bearer {os.environ['LLAMA_API_KEY']}":
            return self.reply(401, {})
        texts = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
        with open(model.with_suffix(".seen"), "a", encoding="utf-8") as seen:
            seen.write(json.dumps({"pid": os.getpid(), "args": args, "env": sorted(os.environ), "texts": texts}) + "\n")
        self.reply(200, {"object": "list", "model": "m", "data": [
            {"object": "embedding", "index": i, "embedding": [1.0, 0.0]} for i in range(len(texts))]})
        if mode == "once":
            threading.Timer(0.3, os._exit, [3]).start()  # once the answer has been read

    def log_message(self, *_):
        pass


HTTPServer((args[args.index("--host") + 1], int(args[args.index("--port") + 1])), Handler).serve_forever()
