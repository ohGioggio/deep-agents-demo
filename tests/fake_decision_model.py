"""A scripted decision model for tests: no network, answers from a list, every call recorded."""
from langchain_core.decisions import BaseDecisionModel, ClassifierResponse
from langchain_core.runnables import ensure_config
from pydantic import Field

ECHOED = "fake-decider-v1"


def noul(probability):
    return {"type": "noul", "noul": probability}


def choice(label, probabilities, confidence=0.9):
    return {"type": "choice", "choice": label, "probabilities": probabilities, "confidence": confidence}


def score(value, probabilities, confidence=0.8):
    levels = sorted(probabilities)
    return {"type": "score", "score": value, "legend": {level: f"level {level}" for level in levels},
            "probabilities": probabilities, "confidence": confidence}


def reply(answers, usage=(11, 3)):
    body = {"model": ECHOED, "answers": answers}
    if usage:
        body["usage"] = {"input_tokens": usage[0], "output_tokens": usage[1]}
    return ClassifierResponse.model_validate(body)


class FakeDecisionModel(BaseDecisionModel):
    """``responses``: ClassifierResponse objects, exceptions to raise, or callables of the questions;
    taken in order (the last one repeats). ``calls`` holds one ``(state, questions, metadata)`` per call."""
    model: str = "fake/decider-v1"
    responses: list = Field(default_factory=list)
    calls: list = Field(default_factory=list)

    @property
    def _provider(self) -> str:
        return "fake"

    def _classify(self, state, questions):
        self.calls.append((state, dict(questions), dict(ensure_config().get("metadata") or {})))
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return item(questions) if callable(item) else item
