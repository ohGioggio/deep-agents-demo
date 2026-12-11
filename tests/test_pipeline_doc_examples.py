"""The JSON examples in the pipeline guide and the LLM file are valid, and the LLM file stays small."""
import json
import re
import unittest
from pathlib import Path

from deep_agents_demo.features.pipelines.validate import validate

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "pipelines"
DOCS = ("GUIDE.md", "PIPELINE-LLM.md")
CAPABILITIES = frozenset({"file_output", "decider"})
_FENCE = re.compile(r"^```json\n(.*?)^```", re.S | re.M)


def definitions(name: str) -> list[dict]:
    """The ```json blocks of a doc that parse to an object with a schema_version."""
    out = []
    for block in _FENCE.findall((EXAMPLES / name).read_text(encoding="utf-8")):
        try:
            value = json.loads(block)
        except ValueError as error:
            if '"schema_version"' in block:
                raise AssertionError(f"{name}: a definition block does not parse: {error}") from error
            continue
        if isinstance(value, dict) and "schema_version" in value:
            out.append(value)
    return out


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class DocExamplesTest(unittest.TestCase):
    def test_doc_examples_validate(self):
        for name in DOCS:
            found = definitions(name)
            self.assertGreaterEqual(len(found), 2, name)
            for definition in found:
                problems = validate(definition, capabilities=CAPABILITIES)
                self.assertEqual(problems, [], f"{name}: {definition.get('description')}")

    def test_llm_file_size(self):
        size = len((EXAMPLES / "PIPELINE-LLM.md").read_bytes().replace(b"\r\n", b"\n"))  # LF, whatever autocrlf did
        # 28 KiB since v0.10.0: the decision steps (decide.*) were added, and any current LLM takes 28 KB.
        self.assertLessEqual(size, 28 * 1024, f"PIPELINE-LLM.md is {size} bytes")

    def test_unparsable_definition_block_fails(self):
        from unittest import mock
        text = '```json\n{"schema_version": 1,\n```\n'
        with mock.patch.object(Path, "read_text", return_value=text):
            with self.assertRaises(AssertionError):
                definitions("GUIDE.md")

    def test_examples_validate(self):
        files = sorted(EXAMPLES.glob("*/pipeline.json"))
        self.assertGreaterEqual(len(files), 2)
        for path in files:
            self.assertEqual(validate(load(path), capabilities=CAPABILITIES), [], str(path))

    def test_docs_embed_both_examples(self):
        triage = load(EXAMPLES / "inbox-triage" / "pipeline.json")
        summarize = load(EXAMPLES / "summarize-report" / "pipeline.json")
        for name in DOCS:
            found = definitions(name)
            self.assertIn(triage, found, name)
            self.assertIn(summarize, found, name)


if __name__ == "__main__":
    unittest.main()
