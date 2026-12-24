"""A mock of the decision endpoint."""
import json
import unittest
from pathlib import Path

import httpx
from langchain_core.decisions import Choice, Noul, Score

from deep_agents_demo.config import DeciderSettings
from deep_agents_demo.providers.decisions import HttpDecisionModel

FIXTURE = json.loads((Path(__file__).parents[1] / "fixtures" / "decisions" / "nvidia_2026-12-11.json")
                     .read_text(encoding="utf-8"))
KEY = "nvapi-SECRET-key-1234567890"


def questions():
    return {name: {"noul": Noul, "choice": Choice, "score": Score}[spec["type"]].model_validate(spec)
            for name, spec in FIXTURE["request"]["questions"].items()}


def decider_settings(**changes):
    values = dict(enabled=True, api_key=KEY)
    values.update(changes)
    return DeciderSettings(**values)


class Wire:
    """A mock endpoint: answers with the scripted outcomes in order and records the requests."""

    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def __call__(self, request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self), trust_env=False)

    @property
    def bodies(self):
        return [json.loads(request.content) for request in self.requests]


def good(body=None, headers=None):
    return httpx.Response(200, json=body or FIXTURE["response"],
                          headers=headers or FIXTURE["response_headers"])


class DeciderCase(unittest.TestCase):
    def make(self, *outcomes, settings=None, **kwargs):
        self.wire = Wire(*(outcomes or (good(),)))
        self.sleeps, self.notes = [], []
        options = dict(client=self.wire.client(), sleep=self.sleeps.append, notify=self.notes.append)
        options.update(kwargs)
        return HttpDecisionModel(settings or decider_settings(), **options)

    def ask(self, decider, state=None, qs=None, config=None):
        return decider.invoke({"state": state or FIXTURE["request"]["state"], "questions": qs or questions()},
                              config)
