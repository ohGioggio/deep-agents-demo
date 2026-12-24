"""A stand-in catalog with all 11 ops of the pipelines spec §3: schemas only, no-op `run`.

Lets the validator and compiler tests run before the file and llm ops exist.
"""
from __future__ import annotations

from dataclasses import replace

from deep_agents_demo.features.pipelines.ops import CATALOG, Op


def _run(ctx, args):
    return {}


def _schema_or_text(args: dict) -> dict:
    schema = args.get("schema")
    return schema if isinstance(schema, dict) and schema.get("type") else \
        {"type": "object", "properties": {"text": {"type": "string"}}}


def _classify_output(args: dict) -> dict:
    labels = args.get("labels")
    props: dict = {name: {"type": "string", "nullable": True}
                   for name in (labels if isinstance(labels, dict) else {})}
    props["confidence"] = {"type": "number"}
    props["reason"] = {"type": "string"}
    return {"type": "object", "properties": props}


def _obj(**props) -> dict:
    return {"type": "object", "properties": props}


_S = {"type": "string"}
_STUBS = [
    Op("file.read_text@1", "Read a file as text.", "local",
       {"file": {"type": "file", "required": True}},
       _obj(name=_S, stem=_S, path=_S, kind=_S, text=_S, chars={"type": "integer"}), _run),
    Op("llm.summarize@1", "Summarise text.", "model",
       {"text": {"type": "string", "required": True}, "max_chars": {"type": "integer"},
        "instructions": {"type": "string"}},
       _obj(text=_S), _run),
    Op("llm.extract@1", "Extract an object.", "model",
       {"text": {"type": "string", "required": True}, "schema": {"type": "object", "required": True},
        "instructions": {"type": "string", "required": True}},
       _schema_or_text, _run),
    Op("llm.classify@1", "Classify text.", "model",
       {"text": {"type": "string", "required": True}, "labels": {"type": "object", "required": True},
        "instructions": {"type": "string"}},
       _classify_output, _run),
    Op("llm.write@1", "Write text or an object.", "model",
       {"instructions": {"type": "string", "required": True}, "context": {"type": "object", "required": True},
        "schema": {"type": "object"}, "max_chars": {"type": "integer"}},
       _schema_or_text, _run),
    Op("file.write@1", "Write a chat file.", "effect",
       {"path": {"type": "string", "required": True}, "content": {"required": True}},
       _obj(path=_S, bytes={"type": "integer"}), _run),
    Op("file.move@1", "Move a chat file.", "effect",
       {"file": {"type": "file", "required": True}, "to_folder": {"type": "string", "required": True}},
       _obj(path=_S), _run),
    Op("file.deliver@1", "Deliver a file.", "effect",
       {"name": {"type": "string", "required": True}, "content": {"type": "string", "required": True},
        "caption": {"type": "string"}},
       _obj(artifact=_obj(name=_S, version={"type": "integer"}, bytes={"type": "integer"}, kind=_S)), _run,
       needs=frozenset({"file_output"})),
]

STUB_CATALOG: dict[str, Op] = {op.id: op for op in _STUBS}
# the validator reads an op's own rules from the op: the stubs of the model ops carry the real ones
for _id in ("llm.summarize@1", "llm.extract@1", "llm.classify@1", "llm.write@1"):
    STUB_CATALOG[_id] = replace(STUB_CATALOG[_id], check=CATALOG[_id].check)
for _id in ("llm.extract@1", "llm.write@1"):
    STUB_CATALOG[_id] = replace(STUB_CATALOG[_id], output=CATALOG[_id].output)
for _id in ("data.filter@1", "data.merge@1", "report.render@1"):
    STUB_CATALOG[_id] = CATALOG[_id]
