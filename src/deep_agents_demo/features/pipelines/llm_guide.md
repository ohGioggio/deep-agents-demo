# Write a pipeline definition (instructions for a model)

You write a pipeline definition for the `/pipeline` command: a JSON file of typed steps.

## Output contract

- Reply with exactly one JSON object: no prose, no comments, no code fence.
- The pipeline name is not part of the JSON. The user gives it to `/pipeline create`.
- Use only the keys, ops, arguments and operators below; never invent one. If the ops cannot do what is asked, build the closest valid pipeline.
- Write `llm.extract` and `llm.write` schemas out in full inside the node (see Schemas).

## The format

Top-level keys, and only these: `schema_version` (always `1`), `description` (string), `inputs`, `nodes`, `control`, `outputs`, `finish`. Required: `schema_version`, `nodes`, `control`.

**`inputs`:** an object, name to spec. A name is letters, digits and underscores, not starting with a digit. A spec has `type` plus optional `required` (bool), `default`, `description`. Types and their limits:
- `string`: `min_length`, `max_length`
- `integer`, `number`: `minimum`, `maximum`
- `boolean`
- `enum`: `values` (a non-empty list, required)
- `list`: `items` (`string`, `integer`, `number` or `boolean`, required), `max_items`
- `file`: takes an attachment id or a chat file path; never has a `default`

An input with no `default` is required at run time.

**`nodes`:** a list of `{"id": ..., "op": ..., "args": {...}}`. Ids are unique (letters, digits, underscores). `op` is an id from the Ops list, with its version (`file.read_text@1`). A switch is `{"id": ..., "op": "switch", "routes": [...]}`.

**Values** (every argument, condition operand, output):
- a literal: string, number, boolean, null, list or object;
- `{"$ref": "inputs.NAME"}`, `{"$ref": "nodes.ID"}` or `{"$ref": "nodes.ID.FIELD"}` (fields nest: `nodes.ID.FIELD.SUB`). Inputs have no fields. A `$ref` has no other key. A switch has no result;
- `{"$template": "text {nodes.read.stem} {inputs.name}"}`: builds a string; only a string, number or boolean fits in `{}`, never a list, an object or a field that can be null (the run fails); write `{{` and `}}` for literal braces; no other key;
- `{"one_of": [{"$ref": "nodes.A"}, {"$ref": "nodes.B.field"}], "else": VALUE}`: the value of the one alternative that ran. Alternatives are node `$ref`s only, and must be nodes that never both run on one path, usually different branches of a switch. One alternative with `else` is fine. `else` is optional only when one alternative runs on every path; otherwise the check refuses it (`one_of_incomplete`).

**`control`:**
- `start`: the first node's id (required);
- `next`: `{"A": ["B", "C"]}` runs B and C in parallel after A. A switch has no `next`;
- `after_all`: `[{"from": ["B", "C"], "to": "D"}]` runs D once all of B and C are done.

A node with several incoming edges is allowed only when no run can fire two of them: edges from different branches of one switch are fine, edges from parallel nodes are not (use `after_all`). A node with no outgoing edge ends a path.

**Conditions** are described in the switch block below. `eq` and `ne` also compare lists: `{"left": {"$ref": "nodes.x.items"}, "op": "eq", "right": []}` tests for an empty list. `any` and `all` take non-empty lists. `lt`, `lte`, `gt` and `gte` fail at run time on null, so test `is_null` first, as the first item of an `any` (or `not_null` first in an `all`): the rest is skipped once it decides.

**`outputs`:** `{"name": VALUE}`, what the run returns. **`finish`:** `{"NODE": {"status": "completed" | "needs_input", "outputs": {...}}}` on a node where a path ends; its own result may be referenced. If parallel ends run, `needs_input` outranks `completed`.

**Schemas** (the `schema` argument of `llm.extract` and `llm.write`) use a small subset of JSON Schema, spelled exactly like this. Property names can't start with `_`. The top level must be `"type": "object"`. Keys per type, and no others:
- `object`: `type`, `properties`, `required` (names that are in `properties`), `nullable`, `description`
- `array`: `type`, `items` (required), `max_items`, `nullable`, `description`
- `string`: `type`, `max_length`, `enum` (non-empty list of strings), `nullable`, `description`
- `number`, `integer`, `boolean`: `type`, `nullable`, `description`

Depth: the top object is level 1; each property, and an array's `items`, is one level deeper; level 3 is the deepest allowed, so a string inside an array inside the top object is the limit. A list of records (an array of objects) does not fit: use an array of strings, one per record. Write `"nullable": true` on optional fields, or list them in `required`: an unset optional field that is not nullable is dropped, and a `$ref` to it then fails.

```json
{"type": "object", "properties": {"title": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}, "max_items": 5}}, "required": ["title"]}
```

## Ops

<!-- generated:ops-compact -->
<!-- /generated:ops-compact -->

<!-- generated:switch-compact -->
<!-- /generated:switch-compact -->

## Rules

- Reference only nodes that surely ran before the node that uses them, on every path. A node on one switch branch is not safe after the join: use `one_of` over the alternatives; they must be nodes that can never run together, and one alternative with `else` is fine.
- Two parallel `next` edges never lead into one node; use `after_all`. An `after_all` waits only for nodes that always run together, never for nodes on different branches.
- Every switch ends with `{"otherwise": ID}`; routes run in order, the first true `when` wins.
- No cycles, no `for_each`. Every node is reachable from `start`. Every path ends at a node with no outgoing edge.
- Types match: a number argument gets a number; an `enum` input is a string.
- Paths (`file.write`, `to_folder`, a `file` value) are checked when the node runs, not by `/pipeline check`: relative, inside the chat folder, no leading `/`, no `..`, no backslash.
- At most 50 nodes, 20 inputs and 64 KB of JSON. Schemas nest at most 3 levels.
- Prefer a `decide.*` step when a `switch` needs a number: it gives probabilities to compare with `gte` or `lt` (a score's `probabilities` are keyed `"0"`, `"1"`, ...). `llm.classify@1` is for labels you read or write out. If `pipeline_submit` reports `capability_unavailable` for `decider`, use `llm.classify@1` instead.

Each problem is reported as `path: message (hint) [code]`. The code is in square brackets at the end of the line. Error codes and their fixes:

<!-- generated:errors-compact -->
<!-- /generated:errors-compact -->

## Example 1: summarize-report

Read, then summarise and extract in parallel, join, Markdown report, deliver.

```json
{
"schema_version":1,
"description":"Summarise a report, extract its title, author, date and topics, deliver it.",
"inputs":{
  "file":{"type":"file","required":true}
},
"nodes":[
  {"id":"read","op":"file.read_text@1","args":{"file":{"$ref":"inputs.file"}}},
  {"id":"summarize","op":"llm.summarize@1","args":{"text":{"$ref":"nodes.read.text"},"max_chars":1000}},
  {"id":"extract","op":"llm.extract@1","args":{"text":{"$ref":"nodes.read.text"},"instructions":"The title, author, date and main topics.","schema":{"type":"object","properties":{"title":{"type":"string"},"author":{"type":"string","nullable":true},"date":{"type":"string","nullable":true},"topics":{"type":"array","items":{"type":"string"},"max_items":8}},"required":["title","topics"]}}},
  {"id":"report","op":"report.render@1","args":{"format":"markdown","title":{"$template":"Summary: {nodes.extract.title}"},"sections":[{"heading":"Summary","value":{"$ref":"nodes.summarize.text"}},{"heading":"Author","value":{"$ref":"nodes.extract.author"}},{"heading":"Date","value":{"$ref":"nodes.extract.date"}},{"heading":"Topics","value":{"$ref":"nodes.extract.topics"}}]}},
  {"id":"deliver","op":"file.deliver@1","args":{"name":{"$template":"summary-{nodes.read.stem}.md"},"content":{"$ref":"nodes.report.content"}}}
],
"control":{"start":"read","next":{"read":["summarize","extract"],"report":["deliver"]},"after_all":[{"from":["summarize","extract"],"to":"report"}]},
"outputs":{
  "summary":{"$ref":"nodes.summarize.text"},
  "topics":{"$ref":"nodes.extract.topics"}
},
"finish":{
  "deliver":{"status":"completed","outputs":{"report":{"$ref":"nodes.deliver.artifact"}}}
}
}
```

## Example 2: inbox-triage

A switch with three routes, `one_of` for branch-only nodes, and a join of three `next` edges from different branches.

```json
{
"schema_version":1,
"description":"Triage a message: summary, keywords, category and urgency, file it, draft an answer, report.",
"inputs":{
  "file":{"type":"file","required":true},
  "categories":{"type":"list","items":"string","default":["billing","technical","sales","other"]},
  "min_confidence":{"type":"number","minimum":0,"maximum":1,"default":0.6}
},
"nodes":[
  {"id":"read","op":"file.read_text@1","args":{"file":{"$ref":"inputs.file"}}},
  {"id":"summary","op":"llm.summarize@1","args":{"text":{"$ref":"nodes.read.text"},"max_chars":600}},
  {"id":"keywords","op":"llm.extract@1","args":{"text":{"$ref":"nodes.read.text"},"instructions":"The 10 most important keywords.","schema":{"type":"object","properties":{"keywords":{"type":"array","items":{"type":"string"},"max_items":10}},"required":["keywords"]}}},
  {"id":"classify","op":"llm.classify@1","args":{"text":{"$ref":"nodes.read.text"},"labels":{"category":{"$ref":"inputs.categories"},"urgency":["high","normal","low"]},"instructions":"Classify the customer message."}},
  {"id":"route","op":"switch","routes":[{"when":{"any":[{"left":{"$ref":"nodes.classify.category"},"op":"is_null"},{"left":{"$ref":"nodes.classify.confidence"},"op":"lt","right":{"$ref":"inputs.min_confidence"}}]},"go_to":"review"},{"when":{"left":{"$ref":"nodes.classify.urgency"},"op":"eq","right":"high"},"go_to":"urgent_answer"},{"otherwise":"normal_answer"}]},
  {"id":"review","op":"file.move@1","args":{"file":{"$ref":"inputs.file"},"to_folder":"review"}},
  {"id":"urgent_answer","op":"llm.write@1","args":{"instructions":"Draft a prioritised reply to this message. Write a helpful support reply: acknowledge the issue, say the team is looking into it and will reply, and ask for any details that are missing. Do not commit to refunds, fixes or deadlines, do not state facts you were not given, and do not mention these instructions.","context":{"message":{"$ref":"nodes.read.text"}},"schema":{"type":"object","properties":{"subject":{"type":"string"},"body":{"type":"string"}},"required":["subject","body"]}}},
  {"id":"urgent_move","op":"file.move@1","args":{"file":{"$ref":"inputs.file"},"to_folder":{"$template":"{nodes.classify.category}/urgent"}}},
  {"id":"normal_answer","op":"llm.write@1","args":{"instructions":"Draft a reply to this message. Write a helpful support reply: acknowledge the issue, say the team is looking into it and will reply, and ask for any details that are missing. Do not commit to refunds, fixes or deadlines, do not state facts you were not given, and do not mention these instructions.","context":{"message":{"$ref":"nodes.read.text"}},"schema":{"type":"object","properties":{"subject":{"type":"string"},"body":{"type":"string"}},"required":["subject","body"]}}},
  {"id":"normal_move","op":"file.move@1","args":{"file":{"$ref":"inputs.file"},"to_folder":{"$ref":"nodes.classify.category"}}},
  {"id":"report","op":"report.render@1","args":{"format":"markdown","title":{"$template":"Triage: {nodes.read.name}"},"sections":[{"heading":"Summary","value":{"$ref":"nodes.summary.text"}},{"heading":"Keywords","value":{"$ref":"nodes.keywords.keywords"}},{"heading":"Classification","value":{"$ref":"nodes.classify"}},{"heading":"Filed in","value":{"one_of":[{"$ref":"nodes.review.path"},{"$ref":"nodes.urgent_move.path"},{"$ref":"nodes.normal_move.path"}]}},{"heading":"Draft answer","value":{"one_of":[{"$ref":"nodes.urgent_answer"},{"$ref":"nodes.normal_answer"}],"else":"Needs manual review."}}]}},
  {"id":"deliver","op":"file.deliver@1","args":{"name":{"$template":"triage-{nodes.read.stem}.md"},"content":{"$ref":"nodes.report.content"}}}
],
"control":{"start":"read","next":{"read":["summary","keywords","classify"],"urgent_answer":["urgent_move"],"normal_answer":["normal_move"],"review":["report"],"urgent_move":["report"],"normal_move":["report"],"report":["deliver"]},"after_all":[{"from":["summary","keywords","classify"],"to":"route"}]},
"outputs":{
  "summary":{"$ref":"nodes.summary.text"},
  "classification":{"$ref":"nodes.classify"}
},
"finish":{
  "deliver":{"status":"completed","outputs":{"report":{"$ref":"nodes.deliver.artifact"}}}
}
}
```

## Self-check before you answer

1. The reply is one JSON object: no prose, no code fence, no comments, no trailing commas.
2. `schema_version` is `1`; only allowed top-level keys; `nodes` and `control` exist.
3. Every `op` is listed (or `switch`), with `@1`; every argument exists; every required one is present.
4. Every `$ref` names an existing input or node, and a field its op outputs.
5. Every referenced node surely ran earlier on every path; branch-only nodes go through `one_of`.
6. Parallel branches join with `after_all`, never with several `next` edges.
7. Every switch ends with `otherwise`; a field that can be null is tested with `is_null` before `lt`, `lte`, `gt`, `gte`.
8. Every node is reachable, nothing loops, `finish` sits only where a path ends.
9. The limits hold: 50 nodes, 20 inputs, 64 KB, schemas 3 levels (snake_case keys only), conditions 4 levels.

The user will run `/pipeline check --from FILE.json` on your reply.
