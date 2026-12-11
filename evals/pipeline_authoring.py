"""Live eval: can the chat model write a valid /pipeline file from PIPELINE-LLM.md alone?

    uv run python -m evals.pipeline_authoring              # 3 requests and the decision-step case, one call each
    uv run python -m evals.pipeline_authoring --model NAME
    uv run python -m evals.pipeline_authoring --dry-run    # no model call: lists the requests

Uses the real chat model from .env, so it makes paid API calls (4 short ones). The system
message is the whole of examples/pipelines/PIPELINE-LLM.md, the user message is the request,
and the reply is taken as is (nothing stripped). It is valid only if the whole reply parses
as JSON and passes the pipeline validator. Replies are saved in evals/out/pipeline_authoring/.

The fourth case asks for a pipeline that needs a decision step. It counts as valid only when the
reply also passes the validator with the decision model available AND has at least one ``decide.*`` node.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from deep_agents_demo.config import Settings  # noqa: E402
from deep_agents_demo.features.pipelines.validate import validate  # noqa: E402
from deep_agents_demo.providers.chat import chat_model  # noqa: E402

GUIDE = ROOT / "examples" / "pipelines" / "PIPELINE-LLM.md"
OUT = ROOT / "evals" / "out" / "pipeline_authoring"
REQUESTS = [
    "Summarise a text file in at most 500 characters and deliver a Markdown report.",
    "Classify a support email as bug, question or feature request; if bug, also extract "
    "steps to reproduce; write a JSON report.",
    "Read a meeting transcript; in parallel extract decisions and action items with owners; "
    "if there are no action items say so in the report; deliver Markdown.",
]
# The decision-step case: valid only with a decide.* node (checked with the decider available).
DECISION_REQUEST = (
    "Read a customer email file. Use the decision model to get the probability that the customer needs "
    "an answer today; if it is above 0.7, write a short reply draft, otherwise say it can wait; "
    "deliver a Markdown report."
)
DECISION_CAPABILITIES = frozenset({"file_output", "decider"})


def settings_from_env() -> Settings:
    load_dotenv(ROOT / ".env", override=False)
    settings = Settings.from_env()
    problem = settings.chat.problem()
    if problem:
        raise SystemExit(problem)
    return settings


def reply_text(reply) -> str:
    """The reply's text; on langchain-core 1.x ``.text`` is a str that is also callable, and joins text blocks."""
    text = getattr(reply, "text", None)
    if callable(text) and not isinstance(text, str):
        text = text()
    return str(text) if isinstance(text, str) else str(reply.content)


def judge(text: str, capabilities: frozenset | None = None) -> dict:
    """valid / invalid (with codes) / not JSON, plus whether the raw reply was code-fenced."""
    fenced = text.lstrip().startswith("```")
    try:
        json.loads(text)
    except ValueError:
        return {"result": "not JSON", "codes": [], "detail": text[:120], "fenced": fenced, "json": False}
    codes = [d.code for d in validate(text, capabilities=capabilities)]
    return {"result": "invalid" if codes else "valid", "codes": codes, "detail": "", "fenced": fenced, "json": True}


def judge_decision(text: str) -> dict:
    """The decision-step case: ``judge`` with the decider available, and a ``decide.*`` node is required."""
    row = judge(text, DECISION_CAPABILITIES)
    if row["result"] == "valid":
        ops = [node.get("op", "") for node in json.loads(text).get("nodes", []) if isinstance(node, dict)]
        if not any(str(op).startswith("decide.") for op in ops):
            row["result"] = "no decide step"
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="chat model id to use instead of the configured one")
    parser.add_argument("--dry-run", action="store_true", help="load the file and requests, no model call")
    args = parser.parse_args(argv)
    if not GUIDE.is_file():
        print(f"Cannot find {GUIDE}")
        return 1
    guide = GUIDE.read_text(encoding="utf-8")
    if args.dry_run:
        print(f"Guide: {GUIDE.relative_to(ROOT)} ({len(guide)} characters)")
        print(f"{len(REQUESTS)} requests:")
        for n, request in enumerate(REQUESTS, 1):
            print(f"  {n}. {request}")
        print(f"plus 1 decision-step case (needs a decide.* node):")
        print(f"  {DECISION_REQUEST}")
        return 0
    settings = settings_from_env()
    model = chat_model(settings, args.model)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    cases = [(request, judge) for request in REQUESTS] + [(DECISION_REQUEST, judge_decision)]
    for n, (request, check) in enumerate(cases, 1):
        start = time.perf_counter()
        reply = model.invoke([SystemMessage(content=guide), HumanMessage(content=request)])
        seconds = time.perf_counter() - start
        text = reply_text(reply)
        row = check(text) | {"n": n, "request": request, "seconds": round(seconds, 1)}
        (OUT / f"{n}.{'json' if row['json'] else 'txt'}").write_text(text, encoding="utf-8")
        rows.append(row)
        print(f"  {n}: {row['result']} {' '.join(row['codes'])} {row['seconds']}s", flush=True)
    print(f"\nModel: {args.model or settings.chat.model}\n")
    print("| # | Request | Result | Codes | Fenced | Seconds |\n| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        result = r["result"] + (f" ({r['detail']!r})" if r["detail"] else "")
        print(f"| {r['n']} | {r['request'][:50]}... | {result} | {', '.join(r['codes'])} | "
              f"{'yes' if r['fenced'] else 'no'} | {r['seconds']} |")
    ok = sum(r["result"] == "valid" for r in rows)
    print(f"\nValid on first try: {ok}/{len(rows)} ({100 * ok // len(rows)}%)")
    print(f"Replies saved in {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
