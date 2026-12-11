"""Live eval: llm.classify@1 (the chat model) against decide.classify@1 (the decision model) on the five triage messages.

    uv run python evals/pipeline_decisions.py              # 5 messages, both ops once
    uv run python evals/pipeline_decisions.py --repeat 3

Each message goes through the real pipeline ops with the labels of examples/pipelines/inbox-triage
(category and urgency). With --repeat 1 that is 5 chat-model calls (a rejected reply is retried once, so
up to 10) and 5 decision-model calls: it makes paid API calls, so run it only when you mean to.
The decision model needs DECIDER_ENABLED=true and a key (see --check-decider).

It prints Markdown: accuracy per field (and both), mean seconds, mean tokens, and calibration
(the share of right answers in each confidence bucket, for every field prediction).
llm.classify gives one confidence for the message, decide.classify one per field.
"""
import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deep_agents_demo.features.pipelines.ops import CATALOG, NodeFailed, OpContext  # noqa: E402
from deep_agents_demo.providers.usage import CURRENT, Tally  # noqa: E402

INBOX = ROOT / "examples" / "pipelines" / "inbox-triage" / "inbox"
LABELS = {"category": ["billing", "technical", "sales", "other"], "urgency": ["high", "normal", "low"]}
INSTRUCTIONS = "Classify the customer message."
METHODS = ("llm.classify@1", "decide.classify@1")
BUCKETS = ("0.0-0.5", "0.5-0.7", "0.7-0.9", "0.9-1.0")


@dataclass(frozen=True)
class Case:
    file: str
    category: str
    urgency: str

    def text(self) -> str:
        return (INBOX / self.file).read_text(encoding="utf-8")


# The expected labels are the ones in the inbox-triage README's results table.
CASES = [
    Case("01-double-charge.txt", "billing", "high"),
    Case("02-api-plan.txt", "sales", "low"),
    Case("03-login-error.txt", "technical", "high"),
    Case("04-export-question.txt", "technical", "low"),
    Case("05-unclear.txt", "other", "low"),
]


def bucket(confidence: float) -> str:
    if confidence < 0.5:
        return BUCKETS[0]
    if confidence < 0.7:
        return BUCKETS[1]
    return BUCKETS[2] if confidence < 0.9 else BUCKETS[3]


def _usage_tokens(usage: dict) -> tuple[int, int]:
    return (sum(u.get("input_tokens", 0) for u in usage.values()),
            sum(u.get("output_tokens", 0) for u in usage.values()))


def _answer(method: str, out: dict) -> dict:
    if method == "llm.classify@1":
        return {"category": out.get("category"), "urgency": out.get("urgency"),
                "category_confidence": out.get("confidence"), "urgency_confidence": out.get("confidence")}
    return {"category": out["category"]["label"], "urgency": out["urgency"]["label"],
            "category_confidence": out["category"]["confidence"], "urgency_confidence": out["urgency"]["confidence"]}


def run_one(method: str, case: Case, chat, decider) -> dict:
    """One op call on one message, timed, with its tokens; a failed node is recorded, not raised."""
    from langchain_core.callbacks import get_usage_metadata_callback
    ctx = OpContext(run_id="eval", node_id=method, model=chat, folder=None, deliver=None, attachments=None,
                    chat="eval", decider=decider, decision_source="eval:pipeline_decisions", user="eval")
    args = {"text": case.text(), "labels": LABELS, "instructions": INSTRUCTIONS}
    tally = Tally()
    token = CURRENT.set(tally)
    row = {"method": method, "case": case.file, "error": None, "category": None, "urgency": None,
           "category_confidence": None, "urgency_confidence": None}
    started = time.perf_counter()
    try:
        with get_usage_metadata_callback() as usage:
            try:
                row.update(_answer(method, CATALOG[method].run(ctx, args)))
            except NodeFailed as error:
                row["error"] = f"{error.code}: {error.message}"
    finally:
        CURRENT.reset(token)
    row["seconds"] = time.perf_counter() - started
    calls, decider_in, decider_out = tally.snapshot()
    chat_in, chat_out = _usage_tokens(usage.usage_metadata)
    row.update(decider_calls=calls, input_tokens=decider_in + chat_in, output_tokens=decider_out + chat_out)
    row["category_ok"] = row["error"] is None and row["category"] == case.category
    row["urgency_ok"] = row["error"] is None and row["urgency"] == case.urgency
    return row


def run_eval(chat, decider, repeat: int = 1) -> list[dict]:
    rows = []
    for _ in range(repeat):
        for case in CASES:
            for method in METHODS:
                rows.append(run_one(method, case, chat, decider))
    return rows


def summarize(rows: list[dict]) -> dict:
    """{method: {"category": (right, total), "urgency": (...), "both": (...)}}"""
    out = {}
    for method in METHODS:
        mine = [r for r in rows if r["method"] == method]
        out[method] = {"category": (sum(r["category_ok"] for r in mine), len(mine)),
                       "urgency": (sum(r["urgency_ok"] for r in mine), len(mine)),
                       "both": (sum(r["category_ok"] and r["urgency_ok"] for r in mine), len(mine))}
    return out


def calibration(rows: list[dict], method: str) -> dict:
    """{bucket: (right, total)} over every field prediction that has a confidence (failed calls are left out)."""
    counts: dict[str, list[int]] = {}
    for r in rows:
        if r["method"] != method or r["error"]:
            continue
        for field in ("category", "urgency"):
            confidence = r[f"{field}_confidence"]
            if isinstance(confidence, (int, float)):
                right, total = counts.setdefault(bucket(confidence), [0, 0])
                counts[bucket(confidence)] = [right + r[f"{field}_ok"], total + 1]
    return {name: tuple(value) for name, value in counts.items()}


def _share(pair) -> str:
    right, total = pair
    return f"{right}/{total} ({round(100 * right / total)}%)" if total else "-"


def render(rows: list[dict], repeat: int, chat: str, decider: str) -> str:
    summary = summarize(rows)
    lines = [f"Chat model: {chat}. Decision model: {decider}. {len(CASES)} messages x {repeat} run"
             f"{'' if repeat == 1 else 's'}.", "",
             "| Method | Category | Urgency | Both | Seconds (mean) | Input tokens | Output tokens |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for method in METHODS:
        mine = [r for r in rows if r["method"] == method]
        mean = lambda key: sum(r[key] for r in mine) / len(mine) if mine else 0  # noqa: E731
        lines.append(f"| {method} | {_share(summary[method]['category'])} | {_share(summary[method]['urgency'])} | "
                     f"{_share(summary[method]['both'])} | {mean('seconds'):.2f} | {mean('input_tokens'):.0f} | "
                     f"{mean('output_tokens'):.0f} |")
    lines += ["", "Calibration: right answers by the confidence the model gave (each field prediction counts once).", "",
              "| Confidence | llm.classify@1 | decide.classify@1 |", "| --- | --- | --- |"]
    llm, dec = calibration(rows, METHODS[0]), calibration(rows, METHODS[1])
    for name in BUCKETS:
        lines.append(f"| {name} | {_share(llm.get(name, (0, 0)))} | {_share(dec.get(name, (0, 0)))} |")
    errors = [r for r in rows if r["error"]]
    if errors:
        lines += ["", f"Failed calls ({len(errors)}), counted as wrong:"]
        lines += [f"- {r['method']} on {r['case']}: {r['error']}" for r in errors]
    return "\n".join(lines)


def main(argv=None, chat=None, decider=None) -> int:
    """``chat`` and ``decider`` are for tests; without them the configured models are used."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", type=int, default=1, help="how many times each message goes through each op")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    names = ("injected chat model", "injected decision model")
    if chat is None or decider is None:
        from deep_agents_demo.config import Settings
        from deep_agents_demo.providers.chat import chat_model
        from deep_agents_demo.startup.resources import decider_problem, make_decider
        load_dotenv(ROOT / ".env", override=False)
        settings = Settings.from_env()
        problem = settings.chat.problem() or decider_problem(settings)
        if problem:
            raise SystemExit(problem)
        chat, decider = chat_model(settings), make_decider(settings)
        names = (settings.chat.model, settings.decider.model)
    rows = run_eval(chat, decider, args.repeat)
    print(render(rows, args.repeat, *names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
