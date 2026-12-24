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
### data.filter@1

*plain code*. Keep the items of a list that match a condition; operands {"$ref": "item.FIELD"} read the item.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `items` | array | yes |  |  |
| `where` | object | yes |  |  |

Output:

| Field | Type |
| --- | --- |
| `items` | array |
| `count` | integer |

### data.merge@1

*plain code*. Build one object from several values: {name: value}.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `values` | object | yes |  |  |

Output:

an object with the names you give it in its arguments

### report.render@1

*plain code*. Render sections as Markdown (string: paragraphs, list: bullets or table, object: a table of the short fields, then the long or multi-line ones as quoted paragraphs) or JSON.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `format` | one of markdown, json | yes |  |  |
| `title` | string | yes |  |  |
| `sections` | array | yes |  | items are {"heading": string, "value": any}; a null shows as a dash, an empty list as (none); items: object |

Output:

| Field | Type |
| --- | --- |
| `content` | string |
| `format` | string |

### decide.check@1

*model*. Ask the decision model a yes/no question about text; returns the probability of yes (0..1, 4 decimals).

Needs: `decider`.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `text` | string | yes |  |  |
| `question` | string | yes |  |  |
| `yes` | string | no |  |  |
| `no` | string | no |  |  |

Output:

| Field | Type |
| --- | --- |
| `probability` | number |

### decide.classify@1

*model*. Pick one label per field with the decision model, in one request; each field returns the label, every label's probability and a confidence (0..1). It never returns null.

Needs: `decider`.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `text` | string | yes |  |  |
| `labels` | object | yes |  | {field: [labels]}; every field needs a non-empty list of strings; a label used in a `$ref` must have no space, dot or brace |
| `instructions` | string | no |  |  |

Output:

one object per field of `labels`: `label` (always one of its labels, never null: add an `other` label), `probabilities` (a number per label) and `confidence` (0–1)

### decide.score@1

*model*. Rate text on an ordered scale with the decision model; returns the expected level (0 is the first) and each level's probability, keyed by the level number as a string.

Needs: `decider`.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `text` | string | yes |  |  |
| `question` | string | yes |  |  |
| `levels` | array | yes |  | 2 to 10 strings, lowest first; `probabilities` is keyed "0", "1", ...; items: string |

Output:

`score` (a number) and `probabilities` (a number per level, keyed "0", "1", ...)

### file.read_text@1

*plain code*. Read an attachment (its Markdown copy when it has one) or a chat file as text, up to 200,000 characters.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `file` | file | yes |  | an attachment id such as `a1`, a chat file path, or an input of type `file` |

Output:

| Field | Type |
| --- | --- |
| `name` | string |
| `stem` | string |
| `path` | string |
| `kind` | string |
| `text` | string |
| `chars` | integer |

### file.write@1

*changes files*. Write a file into the chat folder; an existing name gets -2, -3, ... (never overwrites). content is a string, or an object/list written as indented JSON.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `path` | string | yes |  |  |
| `content` | any | yes |  |  |

Output:

| Field | Type |
| --- | --- |
| `path` | string |
| `bytes` | integer |

### file.move@1

*changes files*. Move a chat file into a folder of the chat, keeping its name (a clash gets -2, ...). An attachment is copied instead (copied: true).

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `file` | file | yes |  | an attachment id such as `a1`, a chat file path, or an input of type `file` |
| `to_folder` | string | yes |  |  |

Output:

| Field | Type |
| --- | --- |
| `path` | string |
| `copied` | boolean |

### file.deliver@1

*changes files*. Deliver a file to the user in the chat, with the same checks as send_file; a resumed run returns the version already delivered.

Needs: `file_output`.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `name` | string | yes |  | ends in .md .txt .csv .html .tex .svg .json .png .jpg .jpeg .docx .xlsx .pptx or .pdf; .json, .csv, .svg and .html content must be valid |
| `content` | string | yes |  |  |
| `caption` | string | no |  |  |

Output:

| Field | Type |
| --- | --- |
| `artifact` | object |
| `artifact.name` | string |
| `artifact.version` | integer |
| `artifact.bytes` | integer |
| `artifact.kind` | string |
| `artifact.path` | string |

### llm.summarize@1

*model*. Summarise text with the model; the length limit (max_chars, default 800) is enforced.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `text` | string | yes |  |  |
| `max_chars` | integer | no | `800` |  |
| `instructions` | string | no |  |  |

Output:

| Field | Type |
| --- | --- |
| `text` | string |

### llm.extract@1

*model*. Extract an object from text; the node's schema (written out in the definition) is enforced.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `text` | string | yes |  |  |
| `schema` | object | yes |  |  |
| `instructions` | string | yes |  |  |

Output:

the object described by its `schema` argument

### llm.classify@1

*model*. Pick one label per field, or null; also returns confidence (0..1) and a reason.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `text` | string | yes |  |  |
| `labels` | object | yes |  | {field: [allowed values]}, for example {"urgency": ["high", "low"]}; a field can't be named `reason` or `confidence` |
| `instructions` | string | no |  |  |

Output:

one field per label (one of its values, or null), plus `confidence` (0–1) and `reason`

### llm.write@1

*model*. Write text, or an object when a schema is given, from instructions and context values.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `instructions` | string | yes |  |  |
| `context` | object | yes |  |  |
| `schema` | object | no |  |  |
| `max_chars` | integer | no |  |  |

Output:

the object described by its `schema` argument; without `schema`, an object with one field `text`
<!-- /generated:ops-compact -->

<!-- generated:switch-compact -->
### switch

*control*. Chooses the next node. It is a node with `"op": "switch"` and `routes` instead of `args`; it has no output, so nothing can reference it.

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `id` | string | yes | the node's name |
| `op` | string | yes | always `"switch"` |
| `routes` | list | yes | `when` routes in order, then one final `otherwise` route |

Routes, tried in order:

- `{"when": CONDITION, "go_to": NODE_ID}`: the first route whose condition is true is taken.
- `{"otherwise": NODE_ID}`: taken when no condition is true. It must be the last route.

A condition is `{"left": VALUE, "op": OPERATOR, "right": VALUE}`. Operators:

| Operator | True when |
| --- | --- |
| `eq` | left equals right (numbers compare as numbers; other types must match exactly) |
| `ne` | left does not equal right |
| `lt` | left is less than right (numbers or strings) |
| `lte` | left is less than or equal to right |
| `gt` | left is greater than right |
| `gte` | left is greater than or equal to right |
| `in` | left is one of the items of the list on the right |
| `not_in` | left is none of the items of the list on the right |
| `is_null` | left is null (takes no `right`) |
| `not_null` | left is not null (takes no `right`) |

Combine conditions with `{"any": [...]}` (at least one is true), `{"all": [...]}` (all are true) and `{"not": CONDITION}`. They can nest up to 4 levels.

Comparison is typed: numbers compare with numbers and strings with strings. `lt`, `lte`, `gt` and `gte` accept only numbers or strings, and `in` and `not_in` need a list on the right. A comparison between types that cannot match is rejected when the pipeline is checked (`type_mismatch`).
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
- `barrier_across_branches`: put the barrier after the branches have joined, and wait only for nodes that always run together
- `capability_unavailable`: enable it (for example `FILE_OUTPUT`, or `DECIDER_ENABLED` for the `decide.*` ops), or leave that op out
- `condition_too_deep`: flatten it: put several tests in one `any` or `all` list
- `cycle`: remove the edge that goes back; pipelines have no loops
- `duplicate_heading`: rename one
- `duplicate_node`: give every node its own id
- `invalid_condition`: write `{"left": ..., "op": ..., "right": ...}` with a known op (`is_null` and `not_null` take no `right`), or one `any`, `all` or `not`
- `invalid_control`: list at least one node in `from`
- `invalid_default`: give a default of the right type within the limits, or remove it (a file input has none)
- `invalid_finish`: use `status` `completed` or `needs_input`, and make `outputs` an object
- `invalid_input_type`: use one of the input types the hint lists (for example `string`, `integer`, `enum`, `file`)
- `invalid_json`: fix the syntax the message points at (quotes, commas, brackets)
- `invalid_limit`: give a positive number, or leave the argument out
- `invalid_name`: use letters, digits and underscores, starting with a letter or underscore
- `invalid_route`: write routes as `{"when": condition, "go_to": ID}` ending with `{"otherwise": ID}`, and let a switch continue only through its routes
- `invalid_schema`: fix what the message says: use only the supported types and keys, and stay within 3 levels
- `invalid_section`: give every section both
- `invalid_template`: write `{"$template": "text {nodes.a.field}"}` with references that exist
- `invalid_type`: use the type the message names
- `invalid_value`: keep each special form alone: `$ref` only, `$template` only, `one_of` with a list of node references
- `join_not_exclusive`: join them with `after_all` instead
- `missing_arg`: add the argument; the reference lists which ones each op requires
- `missing_field`: add the field the path points at
- `no_terminal`: make at least one node have no outgoing edge; this usually means a cycle or a missing last node
- `not_ready`: wrap it in `one_of` with the alternatives that could have run, plus `else` if none may have, or use a node that always runs earlier
- `not_supported`: remove it; use `data.filter` or write the steps out
- `not_terminal`: put `finish` on a node where a path ends
- `one_of_incomplete`: add an alternative for every branch, or an `else` value
- `one_of_not_exclusive`: list only nodes that can never run together (usually different branches of a `switch`); one alternative with `else` is fine
- `reserved_name`: node ids have no `:` or `|` and are not `__start__` or `__end__`; label fields are not `reason`, `confidence` or start with `_`
- `switch_without_otherwise`: end the routes with an `otherwise` route
- `too_complex`: split the pipeline or use fewer switches in a row
- `too_large`: shorten it: fewer nodes, shorter text, smaller examples
- `too_many_inputs`: remove inputs or group them
- `too_many_nodes`: remove nodes or split the pipeline
- `type_mismatch`: pass a value of the expected type; read the message for the two types (a `schema` must be written out, not referenced)
- `unknown_arg`: use the argument names in the reference
- `unknown_field`: remove it or fix its spelling
- `unknown_node`: use the id of a node in `nodes`
- `unknown_op`: use an op from the reference, with its version (for example `llm.summarize@1`)
- `unknown_ref`: refer to `inputs.NAME`, or `nodes.ID.FIELD` of a node that has that output field
- `unreachable`: connect it from `start` or another node, or delete it
- `unsupported_schema_version`: set `schema_version` to 1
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
