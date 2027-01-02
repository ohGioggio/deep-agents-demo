"""A decision model that writes every answer it gives to the decision log.

``LoggedDecisionModel`` wraps another ``BaseDecisionModel``. The caller says who asked and from
where in the run config: ``invoke(request, config={"metadata": {"decision_source": ...,
"decision_user": ...}})``. A log that cannot be written warns once and never stops a decision.
"""
import json
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from langchain_core.decisions import BaseDecisionModel, ClassifierResponse
from langchain_core.runnables import ensure_config
from pydantic import PrivateAttr

UNKNOWN = "unknown"


class LoggedDecisionModel(BaseDecisionModel):
    inner: BaseDecisionModel

    _log: Any = PrivateAttr()
    _notify: Callable[[str], None] = PrivateAttr()
    _warned: bool = PrivateAttr(default=False)
    _lock: Any = PrivateAttr(default_factory=threading.Lock)

    def __init__(self, inner: BaseDecisionModel, log, notify: Callable[[str], None] | None = None):
        super().__init__(inner=inner, model=inner.model)  # type: ignore[call-arg]  # a pydantic field
        self._log = log
        self._notify = notify or (lambda message: None)

    @property
    def _provider(self) -> str:
        return self.inner._provider

    def _classify(self, state, questions) -> ClassifierResponse:
        metadata = ensure_config().get("metadata") or {}
        started = time.monotonic()
        response = self.inner._classify(state, questions)
        latency = round((time.monotonic() - started) * 1000)
        try:
            self._record(state, questions, response, metadata, latency)
        except Exception as error:  # a log that cannot be written never stops a decision
            self._warn(error)
        return response

    def _record(self, state, questions, response, metadata, latency) -> None:
        usage = response.usage
        tokens = (usage["input_tokens"], usage["output_tokens"]) if usage else (0, 0)
        call_id = uuid.uuid4().hex
        for number, (name, question) in enumerate(questions.items()):
            answer = response.answers.get(name)
            answer_json = json.dumps({"model": response.model, "request_id": response.request_id,
                                      "answer": answer.model_dump(mode="json") if answer else None})
            self._log.append(
                call_id=call_id, user=str(metadata.get("decision_user") or UNKNOWN),
                source=str(metadata.get("decision_source") or UNKNOWN),
                provider=self._provider, model=self.model,
                question=f"{name}: {getattr(question, 'instructions', '')}", state=state,
                answer_json=answer_json, latency_ms=latency,
                input_tokens=tokens[0] if number == 0 else None,
                output_tokens=tokens[1] if number == 0 else None)

    def _warn(self, error: Exception) -> None:
        with self._lock:
            if self._warned:
                return
            self._warned = True
        try:
            self._notify(f"The decision log could not be written ({type(error).__name__}); "
                         "decisions continue without it.")
        except Exception:
            pass
