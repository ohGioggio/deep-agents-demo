"""Decision ops: a probability, a label or a level from the decision model, never from the chat model.

Each op sends ONE request (every field of a classify in the same call) and reads back typed answers
with their probabilities, so a switch can set its own threshold. The decision model is in
``ctx.decider``; the runner sets ``ctx.decision_source`` and ``ctx.user`` so the call is logged.
"""
from __future__ import annotations

from langchain_core.decisions import Choice, Noul, NoulCriteria, Score

from deep_agents_demo.providers.decisions import DecisionError
from deep_agents_demo.providers.usage import CURRENT

from ..rules import labels_problem, levels_problem, literal_strings
from .base import NodeFailed, Op, register

QUESTION = "q"
DECIMALS = 4  # outputs are rounded: long floats read badly in a report (and a 16-digit fraction can pass for a card number)


def _round(value: float) -> float:
    return round(value, DECIMALS)


def _ask(ctx, text, questions: dict):
    """One decision call; its tokens count for the node. A DecisionError is a failed node."""
    if ctx.decider is None:
        raise NodeFailed("decider_error", "no decision model is available (set DECIDER_ENABLED=true)")
    config = {"metadata": {"decision_source": ctx.decision_source, "decision_user": ctx.user}}
    try:
        response = ctx.decider.invoke({"state": text, "questions": questions}, config=config)
    except DecisionError as error:
        raise NodeFailed("decider_error", str(error)) from None
    tally = CURRENT.get()
    if tally is not None and response.usage:
        tally.add(response.usage.get("input_tokens", 0), response.usage.get("output_tokens", 0))
    return response


def _answer(response, name: str, kind: str):
    answer = {"noul": response.nouls, "choice": response.choices, "score": response.scores}[kind].get(name)
    if answer is None:
        raise NodeFailed("decider_error", f"the decision model gave no {kind} answer for '{name}'")
    return answer


def _check(ctx, args: dict) -> dict:
    criteria = {key: args[arg] for key, arg in (("true", "yes"), ("false", "no")) if args.get(arg)}
    question = Noul(instructions=args["question"], criteria=NoulCriteria(**criteria) if criteria else None)
    response = _ask(ctx, args["text"], {QUESTION: question})
    return {"probability": _round(_answer(response, QUESTION, "noul").noul)}


def _classify(ctx, args: dict) -> dict:
    labels = args["labels"]
    problem = labels_problem(labels)
    if problem:
        raise NodeFailed("invalid_value", problem)
    extra = f" {args['instructions']}" if args.get("instructions") else ""
    questions = {name: Choice(instructions=f"Which {name} does the text show?{extra}",
                              criteria={label: label for label in values})
                 for name, values in labels.items()}
    response = _ask(ctx, args["text"], questions)
    out = {}
    for name in labels:
        answer = _answer(response, name, "choice")
        out[name] = {"label": answer.choice,
                     "probabilities": {label: _round(p) for label, p in answer.probabilities.items()},
                     "confidence": _round(answer.confidence)}
    return out


def _score(ctx, args: dict) -> dict:
    problem = levels_problem(args["levels"])
    if problem:
        raise NodeFailed("invalid_value", problem)
    response = _ask(ctx, args["text"], {QUESTION: Score(instructions=args["question"],
                                                        criteria=list(args["levels"]))})
    answer = _answer(response, QUESTION, "score")
    return {"score": _round(answer.score),
            "probabilities": {str(level): _round(p) for level, p in answer.probabilities.items()}}


def _probabilities(keys: list[str] | None) -> dict:
    """The schema of ``probabilities``: its keys when the definition gives them, else any object."""
    if keys is None:
        return {"type": "object"}
    # "any_use": a number that may also go where text is wanted (the check then sees no type)
    return {"type": "object", "properties": {key: {"type": "number", "any_use": True} for key in keys}}


def _classify_output(args: dict) -> dict:
    labels = args.get("labels")
    props = {}
    for name, values in (labels if isinstance(labels, dict) else {}).items():
        props[name] = {"type": "object", "properties": {
            "label": {"type": "string"}, "probabilities": _probabilities(values if literal_strings(values) else None),
            "confidence": {"type": "number"}}}
    return {"type": "object", "properties": props, "required": list(props)}


def _score_output(args: dict) -> dict:
    levels = args.get("levels")
    known = literal_strings(levels) and levels_problem(levels) is None
    return {"type": "object", "properties": {
        "score": {"type": "number"},
        "probabilities": _probabilities([str(i) for i in range(len(levels))] if known and levels is not None else None)},
        "required": ["score", "probabilities"]}


def _check_labels(chk, node, name: str, value, path: str) -> None:
    chk.walk_arg(node, name, value, path)
    if name == "labels":
        problem = labels_problem(value, written=True)
        if problem:
            chk.add("invalid_value", path, problem, node=node.id)


def _check_levels(chk, node, name: str, value, path: str) -> None:
    chk.walk_arg(node, name, value, path)
    if name == "levels":
        problem = levels_problem(value, written=True)
        if problem:
            chk.add("invalid_value", path, problem, node=node.id)


register(Op(
    id="decide.check@1",
    description="Ask the decision model a yes/no question about text; returns the probability of yes (0..1, 4 decimals).",
    kind="model",
    args={"text": {"type": "string", "required": True}, "question": {"type": "string", "required": True},
          "yes": {"type": "string"}, "no": {"type": "string"}},
    output={"type": "object", "properties": {"probability": {"type": "number"}}, "required": ["probability"]},
    run=_check,
    needs=frozenset({"decider"}),
    example={"text": {"$ref": "nodes.read.text"}, "question": "Does the customer need an answer today?"},
))
register(Op(
    id="decide.classify@1",
    description="Pick one label per field with the decision model, in one request; each field returns "
                "the label, every label's probability and a confidence (0..1). It never returns null.",
    kind="model",
    args={"text": {"type": "string", "required": True}, "labels": {"type": "object", "required": True},
          "instructions": {"type": "string"}},
    output=_classify_output,
    run=_classify,
    check=_check_labels,
    needs=frozenset({"decider"}),
    example={"text": {"$ref": "nodes.read.text"}, "labels": {"urgency": ["high", "normal", "low"]}},
))
register(Op(
    id="decide.score@1",
    description="Rate text on an ordered scale with the decision model; returns the expected level (0 is "
                "the first) and each level's probability, keyed by the level number as a string.",
    kind="model",
    args={"text": {"type": "string", "required": True}, "question": {"type": "string", "required": True},
          "levels": {"type": "array", "items": {"type": "string"}, "required": True}},
    output=_score_output,
    run=_score,
    check=_check_levels,
    needs=frozenset({"decider"}),
    example={"text": {"$ref": "nodes.read.text"}, "question": "How severe is the problem?",
             "levels": ["cosmetic", "annoying", "blocking"]},
))
