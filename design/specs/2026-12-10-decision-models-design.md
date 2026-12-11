# Decision models (v0.10.0): provider, decision log, and pipeline decision steps

**Status:** draft for the user's approval, 2026-12-11.

**Sources:**
- the handoff `design/backlog/2026-12-10-decision-models-handoff.md`;
- checks run on 2026-12-11 (below).

## Intent

A *decision model* doesn't write text. It takes some content (`state`) and named, typed questions, and returns probabilities. The code compares them with a threshold. This release adds one, served by NVIDIA on the key the app already uses, and uses it where the design already says "the branch is decided by code": pipelines.

**v0.10.0 is the foundation plus pipelines.** Memory (v0.10.1) and guardrails (v0.10.2) are later releases with their own designs.

## What was checked (2026-12-11)

- **NVIDIA's public model list** includes `perplexity-ai/pplx-decider-v1.3` with the endpoints `["/v1/decisions", "/v1/systemone"]`.
- **NVIDIA's documentation for it couldn't be found:** the build page is empty or 404 and the docs page is 404. Perplexity's own API reference (`api.perplexity.ai/v1/decisions`) documents:
  - **request:** `model`, `state` (string, object or array), `questions` (named; `noul`, `choice`, `score`, `locate`), and optional `mode`. Unknown fields return 400;
  - **response:** `model`, `answers` by question name, `usage` `{input_tokens, output_tokens}`. The request id is in the `x-request-id` header;
  - **many questions per request:** one request can carry many questions of mixed types, answered in one pass, with the state billed once;
  - **limits:** under 256K input tokens, and a body under 32 MiB;
  - **errors:** `{"error": {message, type, code, param}}`. A 429 carries `Retry-After`; 500/502/503 should be retried; a 504 may be HTML.
  - **Not documented anywhere:** `/v1/systemone`, NVIDIA's rate limits, and the terms of NVIDIA's free endpoint.
- **LangChain:** `langchain_core.decisions` exists from langchain-core **1.8.0**. It has `BaseDecisionModel` (abstract `_provider`, `_classify`), `Noul`, `Choice`, `Score`, `Box`, `ClassifierRequest`, `ClassifierResponse` (`model`, `answers`, `usage`, `request_id`) and the answer types. `AutoModeMiddleware` and `ModelRouterMiddleware` are in langchain 1.5.x.
- **The upgrade is allowed:** our `deepagents==0.7.34` accepts langchain and langchain-core below 2.0.

## Approaches considered

1. **Pipelines first, on LangChain's types (chosen).** Subclass `BaseDecisionModel` and add pipeline steps. It fits the pipeline design, where code takes branches, and it is self-contained and off by default.
2. **Our own protocol and types.** Rejected: LangChain now has them, and its middlewares take a `BaseDecisionModel`.
3. **Everything at once** (pipelines, memory and guardrails). Rejected: the upgrade, the unknown rate limits and the safety path (guardrails) are separate risks. They are separate releases.

## The design

### 0. The upgrade (its own commit, done first)

Raise langchain and langchain-core to the lowest versions that have decision models. Keep deepagents at 0.7.34. The whole suite and a live chat check pass before any feature code.

### 1. A live probe before the provider is written

`--check-decider` is built first, as a tiny standalone command. It makes one real call to NVIDIA with your key, through the app's settings, never printing the key. It sends one request carrying a `noul`, a `choice` and a `score` question. That settles what the docs don't: whether NVIDIA's route takes several questions per request; the exact answer shapes, which are probably Perplexity's; the error format; and the latency. The provider and its tests are then written against what actually came back, recorded as a test fixture.

### 2. The provider: `providers/decisions.py`

- **`HttpDecisionModel(BaseDecisionModel)`**:
  - **transport:** an injectable `httpx` client and a timeout;
  - **the shared limiter:** the process rate limiter, the same one chat and embeddings use, until we know NVIDIA's limits;
  - **retries:** the embeddings' retry policy (429 honouring `Retry-After`, and 5xx), but never 400 or 401;
  - **errors:** one `DecisionError` whose message says what to do;
  - **grouping:** all of a call's questions go in one request.
- **Wire dialects:** `DECIDERS = ProviderRegistry("decision provider")`, with `decisions` (`/decisions`) registered. `systemone` is registered only if the probe shows how it differs; otherwise it is left out, since nothing documents it. A dialect is two pure functions, `build` and `parse`.
- **The answer types are LangChain's:** `Noul`, `Choice` and `Score`. `Box`/`locate` is not used.
- **Settings**, off by default, documented in `.env.example` and the README:
  - `DECIDER_ENABLED`, `DECIDER_PROVIDER`, `DECIDER_MODEL` and `DECIDER_BASE_URL`;
  - `DECIDER_API_KEY`: blank means it uses the same key as chat;
  - `DECIDER_PATH`, `DECIDER_AUTH_HEADER`, `DECIDER_ENVELOPE` and `DECIDER_TIMEOUT`.

  There is a commented example for Perplexity's own API.
- **One instance** is opened in `Resources`, or `None` when the decider is off.

### 3. The decision log: `persistence/decisions.py`, `data/decisions.sqlite`

- **One row per question**, holding:
  - when, which user and which pipeline node asked;
  - the provider and model;
  - the question name;
  - a hash of the state, plus the state itself cut to 500 characters and passed through `core.secrets.redact`;
  - the answer and its probabilities;
  - the threshold and outcome, when the caller applies one;
  - the latency and tokens.
- **`LoggedDecisionModel`** wraps any `BaseDecisionModel`.
- **`--list-decisions [N]`** shows the last N rows.
- **Why provider and model are in every row:** a threshold is only valid for the model it was tuned on.

### 4. Pipeline decision steps

New ops. `llm.classify@1` is unchanged.

- **`decide.check@1`:**
  - **arguments:** `text`, `question`, and optional `yes`/`no` descriptions;
  - **output:** `{probability}`;
  - the branch condition compares it with a threshold (`gte` / `lt`).
- **`decide.classify@1`:**
  - **arguments:** the same `labels` as `llm.classify@1`. Each field is one `choice` question, and all fields go in one request;
  - **output, per field:** `{label, probabilities, confidence}`.
- **`decide.score@1`:**
  - **arguments:** `text`, `question` and `levels` (2–10 descriptions);
  - **output:** `{score, probabilities}`.

All three:
- **declare `needs={"decider"}`,** so `/pipeline check` and saving a pipeline say "this pipeline needs a decision model (DECIDER_ENABLED)" before a run, not in the middle of one;
- **appear in the generated node reference,** in `llm_guide.md` (when to prefer a decision step over `llm.classify`) and in the designer's prompt;
- **log** every question through `LoggedDecisionModel`, with the pipeline and node.

**A second example,** `examples/pipelines/inbox-triage-decide/`: the same triage, classifying with `decide.classify@1`. Its report shows the probabilities behind each branch.

### 5. Evals

- **`evals/pipeline_decisions.py`:** the five triage messages with known category and urgency, `llm.classify` against `decide.classify`. It reports:
  - accuracy;
  - latency;
  - tokens;
  - calibration: how often the reported confidence matches being right.
- **`evals/pipeline_authoring.py`** gains a case: a model must write a valid pipeline that uses a decision step.

## Goals

- The decider is off by default. Off, every behaviour and test is unchanged.
- `--check-decider` passes with only the NVIDIA key already in `.env`.
- The new triage example runs, and its report shows the probabilities per branch.
- A README table, with the date and model names, compares `llm.classify` and `decide.classify`, including the cases where the decider is worse.

## Non-goals (this release)

Memory and guardrails (the next two releases), `AutoModeMiddleware`, `ModelRouterMiddleware`, `locate`/`Box`, images in the state, and using the decider as an eval judge.

## Anti-goals

- A pipeline that fails halfway because the decider is off.
- The key appearing in any output or log.
- Retrying a request the provider rejected as invalid.
- Decider traffic silently eating the chat's rate limit without the shared limiter knowing.

## Left to the builder

The exact wording of messages and help text, the log's column types, how probabilities show in the report (rounded to 2 places), and the eval's table layout.
