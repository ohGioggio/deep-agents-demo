# Handoff prompt: decision models (System One) on NVIDIA, v2

Replaces the handoff of 2026-11-13. Written against `main` at `efcae4d` (v0.9.5).
You are working in `ohGioggio/deep-agents-demo`. Work the way this repo works:
spec in `design/specs/2026-12-10-decision-models-design.md`, shown to the user,
then a plan, then small commits with their tests. `tests/test_structure.py` must
pass with no exceptions added. Only `ui/` prints.

## What changed since the first handoff

1. **NVIDIA now serves Perplexity's decider on the host and key this repo already
   uses.** Read on 2026-12-10: `GET https://integrate.api.nvidia.com/v1/models`
   lists `perplexity-ai/pplx-decider-v1.3` with `supported_endpoints`
   `["/v1/decisions", "/v1/systemone"]`. NVIDIA's own example is
   `POST https://integrate.api.nvidia.com/v1/decisions`, `Authorization: Bearer
   $NVIDIA_API_KEY`, body `{"model", "state", "questions"}`. build.nvidia.com
   labels it a free endpoint. It is not served on chat completions.
2. **LangChain now has decision models built in.** `langchain_core.decisions`
   (seen in langchain-core 1.9.2 and 1.9.3) has `BaseDecisionModel`, `Noul`,
   `Choice`, `Score`, `ClassifierRequest`, `ClassifierResponse` and the answer
   types; `langchain` 1.5.x has `AutoModeMiddleware` and `ModelRouterMiddleware`
   that take a `classifier: BaseDecisionModel`. So this repo should subclass
   `BaseDecisionModel`, not invent its own protocol and types.
3. **The repo has more places that decide.** Pipelines (`llm.classify@1`) and
   `MemoryDecider` did not exist in November.

## What a decision model is

Not a chat model. You send content (`state`) and named, typed questions; it
returns probabilities. Code compares them to a threshold. Nothing is generated.

Wire format (Perplexity's documentation, read 2026-11-13; NVIDIA's example
matches it, but read NVIDIA's API reference before coding):

- Body: `model`, `state` (string, object or array), `questions` (named).
- `noul`: `instructions`, optional `criteria` `{"true": ..., "false": ...}`.
  Answer `{"type": "noul", "noul": 0.87}`.
- `choice`: `criteria` maps option name to a description. Answer `choice`,
  `probabilities`, `confidence`.
- `score`: `criteria` is an ordered list of 2 to 10 level descriptions. Answer
  `score` (expected value), `probabilities`, `legend`, `confidence`.
- Response: `model`, `answers` by question name, `usage`.
- Errors: read `error.message` and `error.type`; 429 may carry `Retry-After`;
  check the status before parsing a body, which may be HTML on a timeout.

## Read first

- `providers/embeddings.py`, `tests/test_embeddings.py`: the HTTP provider
  pattern here (retries, `Retry-After`, the shared rate limiter, `notify`,
  `httpx.MockTransport` tests, a blank key inheriting `OPENAI_API_KEY`).
- `providers/registry.py`, `providers/rate_limit.py`, `config.py`,
  `startup/resources.py` (`Resources`), `startup/runtime.py` (`features()`).
- `features/pipelines/ops/__init__.py` (`Op`, `OpContext`, `needs`),
  `ops/llm.py` (`llm.classify@1`), `conditions.py`, `docs.py`, `llm_guide.md`,
  `designer.py`, `evals/pipeline_authoring.py`.
- `features/memory/updates.py` (`MemoryDecider`), `recall.py`
  (`AutoRecallMiddleware.recalled`), `evals/memory_updates.py`,
  `evals/memory_recall.py`.
- `features/guardrails/feature.py` (`_execute_is_risky`), `patterns.py`.
- `core/secrets.py`.

## Piece 0: upgrade

`uv.lock` has langchain 1.4.9 and langchain-core 1.7.6, which have no
`langchain_core.decisions` and no `AutoModeMiddleware`. Raise both to versions
that do (find the first ones that include them; 1.5.2 and 1.9.2 are known to),
keep `deepagents==0.7.34` unless it conflicts, run the whole suite, and fix
what moved. Commit this alone, before any feature code.

## Piece 1: the provider

`providers/decisions.py`:

- `HttpDecisionModel(BaseDecisionModel)`: implements `_provider` and
  `_classify(state, questions) -> ClassifierResponse`. It owns transport:
  injectable `httpx` client, timeout, the shared process rate limiter (the
  decider very likely counts against the same NVIDIA per-key limit as chat),
  and the embeddings' retry policy. Never retry 400 or 401. One
  `DecisionError` with a message the user can act on.
- Wire dialects stay swappable: `DECIDERS = ProviderRegistry("decision provider")`
  with `decisions` (default path `/decisions`) and `systemone` (`/systemone`).
  A dialect is two pure functions, `build(model, state, questions) -> (path,
  body)` and `parse(json) -> ClassifierResponse`, tested from documented
  examples. Path, auth header and an optional envelope key are settings, so
  another vendor on the same dialect is configuration only.
- Canonical types are LangChain's (`Noul`, `Choice`, `Score` and their
  answers). Perplexity's `locate` has no LangChain type: leave it out.

Settings (`config.py`, `.env.example`, README table):

    DECIDER_ENABLED=false
    DECIDER_PROVIDER=decisions        # decisions | systemone
    DECIDER_MODEL=perplexity-ai/pplx-decider-v1.3
    DECIDER_BASE_URL=https://integrate.api.nvidia.com/v1
    DECIDER_API_KEY=                  # blank: inherits OPENAI_API_KEY
    DECIDER_PATH=                     # blank: the dialect's default
    DECIDER_AUTH_HEADER=              # blank: Authorization: Bearer
    DECIDER_ENVELOPE=
    DECIDER_TIMEOUT=10

Add commented examples for Perplexity's own API, OpenRouter and a local server.
Open one instance in `Resources.open` (`decider`, None when off). Add
`--check-decider`: one `noul` request with a clear message on failure.

**Decision log** (`persistence/decisions.py`, `data/decisions.sqlite`): time,
user, kind, provider, model, question name, state hash, state cut to 500
characters and passed through `core.secrets.redact`, the answer, threshold,
outcome, latency, tokens. `LoggedDecisionModel` wraps any `BaseDecisionModel`.
CLI: `--list-decisions [N]`. Thresholds are valid only for the model they were
tuned on, which is why provider and model are in every row.

## Piece 2: pipelines (do this first; it fits the design best)

The pipeline spec says branches are decided by code, not by the model. A
probability plus a threshold in the graph is exactly that. Add three ops and
leave `llm.classify@1` as it is (ops are versioned):

- `decide.check@1`: args `text`, `question`, optional `yes`/`no` criteria.
  Output `{probability}`. The graph's condition applies the threshold.
- `decide.classify@1`: same `labels` argument as `llm.classify@1`. One `choice`
  question per field. Output per field: the label, `probabilities`, `confidence`.
- `decide.score@1`: args `text`, `question`, `levels` (2 to 10 descriptions).
  Output `{score, probabilities}`.

They need the decider: use the op `needs` mechanism so `/pipeline check` and
validation say "this pipeline needs a decision model (DECIDER_ENABLED)" before
a run, not in the middle of one. Add the ops to the generated node reference,
to `llm_guide.md` (when to prefer a decision op over `llm.classify`), and to
the designer. Add a second inbox-triage example that classifies with
`decide.classify@1`. Extend `evals/pipeline_authoring.py` so a model must
write a valid pipeline using a decision op.

Eval (`evals/pipeline_decisions.py`): the triage fixtures with known category
and urgency, `llm.classify` against `decide.classify`: accuracy, latency,
tokens, and how often the reported confidence matches being right.

## Piece 3: memory

- **Recall gate.** In `AutoRecallMiddleware.recalled`, with a decider: search a
  wider set (10), ask one `noul` per candidate ("Would knowing this memory change
  or improve the answer to the user's message?", with true and false criteria),
  keep those at or above `MEMORY_RELEVANCE_THRESHOLD` (default 0.5), ordered by
  probability, at most `RECALL_TOP_K`; inject nothing when none pass. The
  existing per-query cache means once per user message. **Fail open**: on
  error, warn once and use today's behavior.
- **`MemoryDecider`.** A `DecisionMemoryDecider` with the same `decide`
  signature: one `choice` over the operations and, when the operation targets
  an existing memory, one `choice` over the candidate ids. Text that must be
  rewritten for an update still comes from the chat model. Select with
  `MEMORY_DECIDER=llm|decision` (default `llm`); on error fall back to the
  chat-model decider.
- Evals: add a `gated` mode and 20 distractor memories to
  `evals/memory_recall.py`, with a `--sweep` over thresholds 0.3 to 0.8 from
  the logged probabilities; add the decision decider to `evals/memory_updates.py`.

## Piece 4: guardrails

Keep the regexes as a floor. `_execute_is_risky` becomes: risky if a pattern
matches, or if the decider's `noul` ("would running this command be
destructive, leak data, or exceed what the user asked?") is at or above
`GUARDRAIL_RISK_THRESHOLD` (default 0.5). The state is the command plus the
last user message. **Fail closed**: on a decider error the command pauses for
the user. The approval preview shows the probability as a reason.

`AutoModeMiddleware` is the built-in alternative, but it blocks a call with an
error message; it never asks the user. That fits one-shot `--prompt` runs, which
today refuse every risky action: offer `GUARDRAIL_AUTO_MODE=true` there only,
and say in the README what it does.

Eval (`evals/guardrail_risk.py`): about 80 labelled commands (safe, risky,
and risky ones written to slip past the regexes: encodings, scripts, indirect
deletes). Report precision and recall for regex alone and regex plus decider.

## Tests (offline, `unittest`)

- Provider with `httpx.MockTransport`: exact request and headers for NVIDIA's
  documented example; all three answer types parsed into LangChain's types;
  429 with `Retry-After`; an HTML error body; 400 and 401 not retried; a custom
  path, auth header and envelope; the rate limiter is used.
- A contract test over every registered dialect.
- Decision log rows, redaction and truncation.
- A scripted `FakeDecisionModel(BaseDecisionModel)` in `tests/` for everything else.
- Pipelines: each op's output schema; `needs` reported by check and validation;
  a branch taken on a threshold; docs regenerate.
- Memory: gate keeps, drops, orders, caps, injects nothing, fails open once;
  decision decider maps choices to operations and falls back.
- Guardrails: regex still pauses with the decider off; decider adds pauses;
  error pauses; preview shows the reason.
- Settings: off by default; with it off, behavior and tests are unchanged.

## Acceptance

- `--check-decider` passes with only the NVIDIA key already in `.env`.
- The new triage example runs and its report shows probabilities per branch.
- Three README tables with dates and model names: pipelines, memory, guardrails,
  each including the cases where the decider is worse.
- Turning the network off mid-session: recall keeps working with one warning;
  a shell command pauses for approval.

## Verify before building

- NVIDIA's API reference for this model: exact request and response, rate
  limits, input size, whether images are accepted, and whether one request may
  hold several questions. Only the catalog entry and one example were read.
- Whether decider calls share the per-key limit with chat and embeddings.
- The first langchain and langchain-core versions that include
  `langchain_core.decisions`, and that they resolve with `deepagents==0.7.34`.
- The fields `ClassifierResponse` requires, before writing `parse`.
- The terms of NVIDIA's free endpoint (it is a trial tier, not a production SLA).

## Out of scope

Room moderator as a `choice` (the moderator also writes the minutes),
`ModelRouterMiddleware` for model routing, injection screening for the web
design of 2026-11-28, span extraction, and using the decider as an eval judge:
published comparisons report that decision models tend to err where LLM
judges err, so keep the code scorers.
