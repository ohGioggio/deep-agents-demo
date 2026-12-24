# How to write a pipeline

A pipeline is a JSON file of steps that runs the same way every time. This guide explains the
format, lists every node, and builds a real pipeline step by step.

- **In a hurry?** Read the [walkthrough](#9-walkthrough-build-inbox-triage-in-five-steps), or paste
  [`PIPELINE-LLM.md`](PIPELINE-LLM.md) into any LLM to have it write one.
- **Two complete examples:** [`inbox-triage`](inbox-triage/pipeline.json) (with a live run in
  its [README](inbox-triage/README.md)) and [`summarize-report`](summarize-report/pipeline.json).
- **Check a file before you import it:** `/pipeline check --from FILE.json`.

## 1. What a pipeline is

A pipeline is a graph of **nodes**. Each node is one step: read a file, call the model, move a
file, build a report. A run goes like this:

- **Start.** The run begins at the `start` node.
- **Parallel steps.** When a node lists several nodes in `next`, they all start at once.
- **Joins.** `after_all` waits until every node of a group is done, then starts one node.
- **Routes decided by code.** A `switch` node compares fields with fixed rules and picks one
  route. The model never picks the route. It only fills in fields, and the switch reads them.
- **Typed data.** Every node has declared output fields. Model nodes are checked against their
  schema before the next node sees the result. `/pipeline create` and `/pipeline check`
  verify, before anything runs, that each reference points at a field that exists and that
  the node it names has surely run by then.
- **End.** A node with nothing after it ends its path. The run is done when every path has
  ended. `outputs` and `finish` say what the run returns.

The pipeline name is not in the file. You choose it with `/pipeline create NAME --from FILE`.

## 2. The file: top-level keys

```json
{
  "schema_version": 1,
  "description": "What it does, in one line.",
  "inputs": {},
  "nodes": [{"id": "read", "op": "file.read_text@1", "args": {"file": "a1"}}],
  "control": {"start": "read"},
  "outputs": {"text": {"$ref": "nodes.read.text"}},
  "finish": {}
}
```

| Key | Required | What it holds |
| --- | --- | --- |
| `schema_version` | yes | always `1` |
| `description` | no | a string |
| `inputs` | no | the values a run is given: `inputs` below |
| `nodes` | yes | the steps, a list |
| `control` | yes | the order: `start`, `next`, `after_all` |
| `outputs` | no | what the run returns |
| `finish` | no | what a terminal node adds to the result |

Any other key is rejected (`unknown_field`). The file is at most 64 KB, with at most 50 nodes
and 20 inputs.

A node is `{"id": ..., "op": ..., "args": {...}}`. Ids are unique. Use letters, digits and
underscores, because an id appears in `nodes.ID.FIELD` references. `op` names what the node
does, with a version: `file.read_text@1`. A `switch` has `"op": "switch"` and `routes` instead
of `args`. Unknown keys are rejected here too.

## 3. `inputs`

`inputs` maps a name to a spec. A name is letters, digits and underscores and does not start
with a digit. A spec has a `type` and these optional keys: `required` (true or false),
`default`, `description`.

An input without a `default` must be given when the pipeline runs, whether or not you wrote
`required`. Give an input a `default` to make it optional.

| Type | Value | Limit keys |
| --- | --- | --- |
| `string` | text | `min_length`, `max_length` |
| `integer` | a whole number | `minimum`, `maximum` |
| `number` | any number | `minimum`, `maximum` |
| `boolean` | `true` or `false` | none |
| `enum` | one of a fixed list | `values` (required, a non-empty list) |
| `list` | a list of scalars | `items` (required: `string`, `integer`, `number` or `boolean`), `max_items` |
| `file` | an attachment id (`a2`) or a path in the chat folder | none; a file input has no `default` |

A `default` must fit its own type and limits. Booleans are not numbers: `true` is not an
`integer`.

```json
"inputs": {
  "file": {"type": "file", "required": true},
  "format": {"type": "enum", "values": ["markdown", "json"], "default": "markdown"},
  "min_confidence": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.6},
  "categories": {"type": "list", "items": "string", "default": ["billing", "other"]}
}
```

At run time, `key=value` is read as JSON when it is valid JSON (`min_confidence=0.8`), and
as text otherwise.

## 4. Values

Every argument of a node, every operand of a condition and every output is a **value**. A
value is one of these.

**A literal.** A string, number, boolean, `null`, list or object, written as it is:
`"max_chars": 600`.

**A reference** with `$ref`. It takes a value from an input or from a node that ran before.

| Path | Means |
| --- | --- |
| `inputs.NAME` | the input called NAME (an input has no fields) |
| `nodes.ID` | the whole output of node ID |
| `nodes.ID.FIELD` | one field of it; fields nest: `nodes.ID.FIELD.SUB` |

```json
{"$ref": "nodes.read.text"}
```

A `$ref` has no other key beside it. A `switch` has no output, so it cannot be referenced.
Which fields a node has is in the [node reference](#7-node-reference).

**A template** with `$template`. It builds a string out of text and references in `{...}`.

```json
{"$template": "triage-{nodes.read.stem}.md"}
```

- Only a string, number or boolean can go inside the braces. An object or a list is an error
  when you check the file. A field that is `null` at run time fails the node, and `check`
  cannot see that, so do not interpolate a field that can be null.
- To write a brace, double it: `{{` is `{` and `}}` is `}`.
- A `$template` has no other key beside it.

**A choice** with `one_of`. It takes the value of whichever alternative ran, for nodes that
exist on one branch only.

```json
{"one_of": [{"$ref": "nodes.urgent_move.path"}, {"$ref": "nodes.normal_move.path"}],
 "else": "not filed"}
```

- Every alternative is a `$ref` to a node (not an input).
- The alternatives must never both run on one path, usually because they lie on different
  branches of one switch. If two of them can run on the same path, `/pipeline check` says
  `one_of_not_exclusive`. One alternative with an `else` is fine.
- `else` is used when none of the alternatives ran. It can be left out only if one of them
  runs on every path; otherwise the check refuses the `one_of` (`one_of_incomplete`).
- Why it exists: a plain reference to a node on one branch is refused after the branches
  meet, because on another path that node never ran (`not_ready`).

Values can nest: an object or list argument may hold references and templates inside it.

## 5. Control

`control` says in what order nodes run.

```json
"control": {
  "start": "read",
  "next": {"read": ["summary", "classify"]},
  "after_all": [{"from": ["summary", "classify"], "to": "route"}]
}
```

- **`start`** (required): the first node.
- **`next`:** `{"A": ["B", "C"]}` runs B and C, in parallel, once A is done. A `switch`
  has no entry in `next`; it continues through its routes.
- **`after_all`:** `{"from": ["B", "C"], "to": "D"}` runs D once all of B and C are done.
  `from` lists at least one node, and they must always run together on a path.

A node with nothing after it is **terminal**: its path ends there.

### Joins: when several edges may meet

A node can have several incoming edges, but only when no run can fire two of them. Each edge
that fires would start the node, so two firing together would run it twice.

- **Edges from different branches of one switch may meet.** Only one branch runs, so only
  one edge fires. In the triage example, `review`, `urgent_move` and `normal_move` all list
  `report` in `next`.
- **Edges from parallel nodes may not meet.** If `summary` and `keywords` both list `route`
  in `next`, `route` would run twice. Use `after_all` for that. The error is
  `join_not_exclusive`.

### `switch` and its routes

A `switch` is a node with `routes` instead of `args`. The first route whose `when` is true is
taken. The last route is `{"otherwise": ID}` and is required.

```json
{"id": "route", "op": "switch", "routes": [
  {"when": {"left": {"$ref": "nodes.classify.urgency"}, "op": "eq", "right": "high"}, "go_to": "urgent"},
  {"otherwise": "normal"}]}
```

A switch's targets run only when chosen; the others are skipped. Nodes that follow a skipped
node on its branch are skipped too.

### Conditions

A condition is `{"left": VALUE, "op": OPERATOR, "right": VALUE}`. `left` and `right` are values:
literals or references.

| Operator | True when |
| --- | --- |
| `eq`, `ne` | left equals, or does not equal, right |
| `lt`, `lte`, `gt`, `gte` | left is less than, at most, more than, at least right |
| `in`, `not_in` | left is, or is not, an item of the list on the right |
| `is_null`, `not_null` | left is, or is not, `null`. No `right` |

Combine conditions with `{"any": [...]}` (at least one is true), `{"all": [...]}` (all are
true) and `{"not": CONDITION}`. `any` and `all` take a non-empty list. Conditions nest at most
4 levels deep.

**Comparison is typed.** `eq` and `ne` also compare lists and objects, so
`{"left": {"$ref": "nodes.x.items"}, "op": "eq", "right": []}` tests for an empty list.
- `eq`, `ne` and `in`: numbers compare with numbers (`1` equals `1.0`). Other types must be
  the same type to be equal, so the string `"1"` is not the number `1`, and nothing equals
  `null` except `null`.
- `lt`, `lte`, `gt`, `gte`: both sides are numbers, or both are strings. Anything else is an
  error.
- `/pipeline check` rejects a comparison whose types it can tell cannot match
  (`type_mismatch`). A value it cannot know in advance, such as a model field, is checked when
  the run reaches it.

### Why you test `is_null` first

A classification field can be `null` when the model finds no fitting label. `null < 0.6`
is an error, not `false`, and the run fails at the switch. So test for `null` before you
compare, in the same `any`:

```json
{"any": [
  {"left": {"$ref": "nodes.classify.category"}, "op": "is_null"},
  {"left": {"$ref": "nodes.classify.confidence"}, "op": "lt", "right": 0.6}]}
```

`any` stops at the first true condition, so the `lt` is not evaluated when the category is
`null`. (Here the `lt` is on `confidence`, which is never null; the pattern matters for any
field that can be.) In an `all`, put `not_null` first the same way.

## 6. `outputs` and `finish`

**`outputs`** maps a name to a value. These are what the run returns, and what the chat prints.

```json
"outputs": {"summary": {"$ref": "nodes.summary.text"}}
```

An output may only refer to a node that ran on every path, or to branch nodes through
`one_of`.

**`finish`** is attached to a node where a path ends. It adds a status and outputs for runs
that end there.

```json
"finish": {"deliver": {"status": "completed", "outputs": {"report": {"$ref": "nodes.deliver.artifact"}}}}
```

- The key is a terminal node: nothing follows it, neither through `next`, a route nor as a
  source of `after_all`, and it is not a `switch`.
- `status` is `completed` or `needs_input`.
- Its own node's result may be referenced there.
- When several ends run (parallel branches), the run's status is the most serious one
  (`needs_input` outranks `completed`) and all their outputs are returned.

## 7. Node reference

Generated from the code, so it is always current. Arguments marked "yes" in Required must be
present. A model node's output depends on its `schema` or `labels`.

A `schema` (in `llm.extract` and `llm.write`) is a small subset of JSON Schema: types
`object`, `array`, `string`, `number`, `integer`, `boolean`; `properties` and `required` on an
object; `items` and `max_items` on an array; `max_length` and `enum` on a string; `nullable`
and `description` anywhere. It nests at most 3 levels and must be written out in the node,
not referenced. The top level must be an `object` and is level 1; each property, and an
array's `items`, is one level deeper. So an array of strings inside the top object is the
deepest that fits, and an array of objects does not: use an array of strings, one per record.
Keys are snake_case (`max_items`, not `maxItems`), and any other key is rejected. Mark
optional fields `nullable: true` or list them in `required`: an unset optional field that is
not nullable is dropped, and a reference to it then fails when the run reaches it.
A property name can't start with `_`, or be `model_config`, `model_dump` or `model_validate`
(with their variants).

<!-- generated:ops -->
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

Example:

```json
{
  "id": "NAME",
  "op": "data.filter@1",
  "args": {
    "items": {
      "$ref": "nodes.extract.items"
    },
    "where": {
      "left": {
        "$ref": "item.urgency"
      },
      "op": "eq",
      "right": "high"
    }
  }
}
```

### data.merge@1

*plain code*. Build one object from several values: {name: value}.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `values` | object | yes |  |  |

Output:

an object with the names you give it in its arguments

Example:

```json
{
  "id": "NAME",
  "op": "data.merge@1",
  "args": {
    "values": {
      "summary": {
        "$ref": "nodes.sum.text"
      }
    }
  }
}
```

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

Example:

```json
{
  "id": "NAME",
  "op": "report.render@1",
  "args": {
    "format": "markdown",
    "title": "Report",
    "sections": [
      {
        "heading": "Summary",
        "value": {
          "$ref": "nodes.sum.text"
        }
      }
    ]
  }
}
```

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

Example:

```json
{
  "id": "NAME",
  "op": "decide.check@1",
  "args": {
    "text": {
      "$ref": "nodes.read.text"
    },
    "question": "Does the customer need an answer today?"
  }
}
```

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

Example:

```json
{
  "id": "NAME",
  "op": "decide.classify@1",
  "args": {
    "text": {
      "$ref": "nodes.read.text"
    },
    "labels": {
      "urgency": [
        "high",
        "normal",
        "low"
      ]
    }
  }
}
```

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

Example:

```json
{
  "id": "NAME",
  "op": "decide.score@1",
  "args": {
    "text": {
      "$ref": "nodes.read.text"
    },
    "question": "How severe is the problem?",
    "levels": [
      "cosmetic",
      "annoying",
      "blocking"
    ]
  }
}
```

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

Example:

```json
{
  "id": "NAME",
  "op": "file.read_text@1",
  "args": {
    "file": {
      "$ref": "inputs.file"
    }
  }
}
```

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

Example:

```json
{
  "id": "NAME",
  "op": "llm.summarize@1",
  "args": {
    "text": {
      "$ref": "nodes.read.text"
    },
    "max_chars": 600
  }
}
```

### llm.extract@1

*model*. Extract an object from text; the node's schema (written out in the definition) is enforced.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `text` | string | yes |  |  |
| `schema` | object | yes |  |  |
| `instructions` | string | yes |  |  |

Output:

the object described by its `schema` argument

Example:

```json
{
  "id": "NAME",
  "op": "llm.extract@1",
  "args": {
    "text": {
      "$ref": "nodes.read.text"
    },
    "instructions": "The 10 most important keywords.",
    "schema": {
      "type": "object",
      "properties": {
        "keywords": {
          "type": "array",
          "items": {
            "type": "string"
          }
        }
      },
      "required": [
        "keywords"
      ]
    }
  }
}
```

### llm.classify@1

*model*. Pick one label per field, or null; also returns confidence (0..1) and a reason.

| Argument | Type | Required | Default | Notes |
| --- | --- | --- | --- | --- |
| `text` | string | yes |  |  |
| `labels` | object | yes |  | {field: [allowed values]}, for example {"urgency": ["high", "low"]}; a field can't be named `reason` or `confidence` |
| `instructions` | string | no |  |  |

Output:

one field per label (one of its values, or null), plus `confidence` (0–1) and `reason`

Example:

```json
{
  "id": "NAME",
  "op": "llm.classify@1",
  "args": {
    "text": {
      "$ref": "nodes.read.text"
    },
    "labels": {
      "urgency": [
        "high",
        "normal",
        "low"
      ]
    }
  }
}
```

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

Example:

```json
{
  "id": "NAME",
  "op": "llm.write@1",
  "args": {
    "instructions": "Draft a reply.",
    "context": {
      "message": {
        "$ref": "nodes.read.text"
      }
    }
  }
}
```
<!-- /generated:ops -->

<!-- generated:switch -->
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

Example:

```json
{
  "id": "route",
  "op": "switch",
  "routes": [
    {
      "when": {
        "left": {
          "$ref": "nodes.classify.urgency"
        },
        "op": "eq",
        "right": "high"
      },
      "go_to": "urgent"
    },
    {
      "otherwise": "normal"
    }
  ]
}
```
<!-- /generated:switch -->

## 8. Common errors

`/pipeline create` and `/pipeline check` print each problem as `path: message (hint) [code]`; the
code is the last thing on the line, in square brackets, and the hint is left out when there is none. The
codes:

<!-- generated:errors -->
| Code | What it means | How to fix it |
| --- | --- | --- |
| `barrier_across_branches` | an `after_all` barrier waits for nodes that never all run on one path (they sit on different `switch` branches, or only some of them run) | put the barrier after the branches have joined, and wait only for nodes that always run together |
| `capability_unavailable` | the node's op needs something this chat does not have, such as file output | enable it (for example `FILE_OUTPUT`, or `DECIDER_ENABLED` for the `decide.*` ops), or leave that op out |
| `condition_too_deep` | a condition nests `any`, `all` and `not` more than 4 levels deep | flatten it: put several tests in one `any` or `all` list |
| `cycle` | the control graph loops back to a node it already passed | remove the edge that goes back; pipelines have no loops |
| `duplicate_heading` | two sections of a JSON report have the same heading, and it keeps one value per heading | rename one |
| `duplicate_node` | two nodes have the same `id` | give every node its own id |
| `invalid_condition` | a condition is malformed: it is not an object, an `any`/`all` list is empty, or `left`, `op` or `right` is missing, unknown or extra | write `{"left": ..., "op": ..., "right": ...}` with a known op (`is_null` and `not_null` take no `right`), or one `any`, `all` or `not` |
| `invalid_control` | a barrier in `control.after_all` lists no `from` node | list at least one node in `from` |
| `invalid_default` | an input's `default` does not fit its own type or limits, or it is on a `file` input | give a default of the right type within the limits, or remove it (a file input has none) |
| `invalid_finish` | a `finish` entry has a bad `status` or `outputs` | use `status` `completed` or `needs_input`, and make `outputs` an object |
| `invalid_input_type` | an input has a `type` that does not exist | use one of the input types the hint lists (for example `string`, `integer`, `enum`, `file`) |
| `invalid_json` | the file is not valid JSON, or it holds values JSON cannot store | fix the syntax the message points at (quotes, commas, brackets) |
| `invalid_limit` | a limit such as `max_chars` is negative | give a positive number, or leave the argument out |
| `invalid_name` | an input name is not a valid name | use letters, digits and underscores, starting with a letter or underscore |
| `invalid_route` | a `switch` route is malformed, `routes` is on a node that is not a `switch`, or `control.next` starts from a `switch` | write routes as `{"when": condition, "go_to": ID}` ending with `{"otherwise": ID}`, and let a switch continue only through its routes |
| `invalid_schema` | the `schema` argument of `llm.extract` or `llm.write` breaks the supported schema subset | fix what the message says: use only the supported types and keys, and stay within 3 levels |
| `invalid_section` | a `report.render` section lacks `heading` or `value` | give every section both |
| `invalid_template` | a `$template` string is malformed | write `{"$template": "text {nodes.a.field}"}` with references that exist |
| `invalid_type` | a value has the wrong JSON type, for example `nodes` is not a list | use the type the message names |
| `invalid_value` | a value has the right type but a wrong shape, for example a `$ref` with other keys beside it | keep each special form alone: `$ref` only, `$template` only, `one_of` with a list of node references |
| `join_not_exclusive` | two `next` edges from branches that can run together lead into one node, so it would run twice | join them with `after_all` instead |
| `missing_arg` | a node leaves out a required argument | add the argument; the reference lists which ones each op requires |
| `missing_field` | a required field is missing from the definition, a node, an input or the control block | add the field the path points at |
| `no_terminal` | no path from `start` ends at a terminal node | make at least one node have no outgoing edge; this usually means a cycle or a missing last node |
| `not_ready` | a value uses a node that has not surely run by then on every path | wrap it in `one_of` with the alternatives that could have run, plus `else` if none may have, or use a node that always runs earlier |
| `not_supported` | the definition uses something this version does not have, such as `for_each` | remove it; use `data.filter` or write the steps out |
| `not_terminal` | a `finish` entry names a node that has outgoing edges, or a `switch` | put `finish` on a node where a path ends |
| `one_of_incomplete` | a `one_of` without `else` has a path on which none of its alternatives runs | add an alternative for every branch, or an `else` value |
| `one_of_not_exclusive` | a `one_of` lists nodes that can run on the same path, or lists a node twice | list only nodes that can never run together (usually different branches of a `switch`); one alternative with `else` is fine |
| `reserved_name` | a node id or a `llm.classify` label field uses a name the app needs for itself | node ids have no `:` or `\|` and are not `__start__` or `__end__`; label fields are not `reason`, `confidence` or start with `_` |
| `switch_without_otherwise` | the last route of a `switch` is not `{"otherwise": ID}` | end the routes with an `otherwise` route |
| `too_complex` | the graph has too many `switch` paths (more than 10,000) to check | split the pipeline or use fewer switches in a row |
| `too_large` | the definition is larger than 64 KB | shorten it: fewer nodes, shorter text, smaller examples |
| `too_many_inputs` | the definition has more than 20 inputs | remove inputs or group them |
| `too_many_nodes` | the definition has more than 50 nodes | remove nodes or split the pipeline |
| `type_mismatch` | a value has a type the place does not accept: an argument, a condition or a `$template` | pass a value of the expected type; read the message for the two types (a `schema` must be written out, not referenced) |
| `unknown_arg` | a node passes an argument its op does not have (or a `switch` has `args`) | use the argument names in the reference |
| `unknown_field` | a field is not part of the format | remove it or fix its spelling |
| `unknown_node` | a node id in `control`, a route or `finish` does not exist | use the id of a node in `nodes` |
| `unknown_op` | a node's `op` is not in the catalog | use an op from the reference, with its version (for example `llm.summarize@1`) |
| `unknown_ref` | a `$ref` points at an input, node or field that does not exist, or at a switch | refer to `inputs.NAME`, or `nodes.ID.FIELD` of a node that has that output field |
| `unreachable` | a node can never run, because no path leads to it | connect it from `start` or another node, or delete it |
| `unsupported_schema_version` | `schema_version` is not a version this app reads | set `schema_version` to 1 |
<!-- /generated:errors -->

## 9. Walkthrough: build inbox-triage in five steps

The goal: read a customer message, summarise it, pull keywords and classify it in parallel,
route it by category and urgency, file it, draft an answer and deliver a report. Each step
adds a piece. The last step is the whole file, the same as
[`inbox-triage/pipeline.json`](inbox-triage/pipeline.json).

### Step 1. Read the file

One input, one node. The input is a `file`; `file.read_text@1` returns its `text`, `name` and
`stem`.

```json
{
  "schema_version": 1,
  "description": "Triage a message.",
  "inputs": {"file": {"type": "file", "required": true}},
  "nodes": [
    {"id": "read", "op": "file.read_text@1", "args": {"file": {"$ref": "inputs.file"}}}
  ],
  "control": {"start": "read"}
}
```

`read` has nothing after it, so it is a terminal node. This file is already valid:
`/pipeline check --from step1.json` prints OK.

### Step 2. Three model steps in parallel

Summarise, extract keywords and classify. All three read `nodes.read.text` and none needs
another, so `read` starts all three at once. Then a join waits for them with `after_all`.

```json
{"id": "summary", "op": "llm.summarize@1", "args": {"text": {"$ref": "nodes.read.text"}, "max_chars": 600}},
{"id": "classify", "op": "llm.classify@1", "args": {
  "text": {"$ref": "nodes.read.text"},
  "labels": {"category": {"$ref": "inputs.categories"}, "urgency": ["high", "normal", "low"]},
  "instructions": "Classify the customer message."}}
```

```json
"next": {"read": ["summary", "keywords", "classify"]},
"after_all": [{"from": ["summary", "keywords", "classify"], "to": "route"}]
```

(`keywords` is an `llm.extract@1` node with a `schema`; see the full file in step 5.) The
`categories` input is a `list` with a `default`, so the pipeline runs without it.
`classify` returns one field per label (`category`, `urgency`), plus `confidence` and `reason`.

### Step 3. Route by a switch

Low confidence or no category goes to `review`. Urgent messages go to `urgent_answer`.
Everything else goes to `normal_answer`.

```json
{"id": "route", "op": "switch", "routes": [
  {"when": {"any": [{"left": {"$ref": "nodes.classify.category"}, "op": "is_null"},
                    {"left": {"$ref": "nodes.classify.confidence"}, "op": "lt", "right": {"$ref": "inputs.min_confidence"}}]},
   "go_to": "review"},
  {"when": {"left": {"$ref": "nodes.classify.urgency"}, "op": "eq", "right": "high"}, "go_to": "urgent_answer"},
  {"otherwise": "normal_answer"}]}
```

A message the model could not label (`category` is `null`) goes to review, and `lt` is not
evaluated for it. (`confidence` itself is always a number.) The routes are tried in
order, and `otherwise` closes the list. `route` is not in `control.next`: a switch continues
through its routes.

### Step 4. The branches

Each of the two answer branches drafts a reply with `llm.write@1` and then files the message
with `file.move@1`. The review branch only moves the file.

```json
"next": {"urgent_answer": ["urgent_move"], "normal_answer": ["normal_move"],
         "review": ["report"], "urgent_move": ["report"], "normal_move": ["report"]}
```

`review`, `urgent_move` and `normal_move` all lead into `report`. That is allowed, because
they lie on different branches of `route`, so only one of them runs. The urgent branch files
into `{nodes.classify.category}/urgent` with a `$template`.

### Step 5. Report, deliver, and the whole file

The report shows what ran. Where a node exists on one branch only, `one_of` takes whichever
ran: `Filed in` takes the path of `review`, `urgent_move` or `normal_move`, and `Draft answer`
takes one of the two answers, with `else` for the review branch, where there is none.
`deliver` sends the report to the chat. `outputs` returns the summary and the classification,
and `finish` attaches the delivered file to the end of the path.

```json
{
  "schema_version": 1,
  "description": "Triage a message: summary, keywords, category and urgency, file it, draft an answer, report.",
  "inputs": {
    "file": {"type": "file", "required": true},
    "categories": {"type": "list", "items": "string", "default": ["billing", "technical", "sales", "other"]},
    "min_confidence": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.6}
  },
  "nodes": [
    {"id": "read", "op": "file.read_text@1", "args": {"file": {"$ref": "inputs.file"}}},
    {"id": "summary", "op": "llm.summarize@1", "args": {"text": {"$ref": "nodes.read.text"}, "max_chars": 600}},
    {"id": "keywords", "op": "llm.extract@1", "args": {
      "text": {"$ref": "nodes.read.text"},
      "instructions": "The 10 most important keywords.",
      "schema": {"type": "object", "properties": {"keywords": {"type": "array", "items": {"type": "string"}, "max_items": 10}},
                 "required": ["keywords"]}}},
    {"id": "classify", "op": "llm.classify@1", "args": {
      "text": {"$ref": "nodes.read.text"},
      "labels": {"category": {"$ref": "inputs.categories"}, "urgency": ["high", "normal", "low"]},
      "instructions": "Classify the customer message."}},
    {"id": "route", "op": "switch", "routes": [
      {"when": {"any": [{"left": {"$ref": "nodes.classify.category"}, "op": "is_null"},
                        {"left": {"$ref": "nodes.classify.confidence"}, "op": "lt", "right": {"$ref": "inputs.min_confidence"}}]},
       "go_to": "review"},
      {"when": {"left": {"$ref": "nodes.classify.urgency"}, "op": "eq", "right": "high"}, "go_to": "urgent_answer"},
      {"otherwise": "normal_answer"}]},
    {"id": "review", "op": "file.move@1", "args": {"file": {"$ref": "inputs.file"}, "to_folder": "review"}},
    {"id": "urgent_answer", "op": "llm.write@1", "args": {
      "instructions": "Draft a prioritised reply to this message. Write a helpful support reply: acknowledge the issue, say the team is looking into it and will reply, and ask for any details that are missing. Do not commit to refunds, fixes or deadlines, do not state facts you were not given, and do not mention these instructions.", "context": {"message": {"$ref": "nodes.read.text"}},
      "schema": {"type": "object", "properties": {"subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["subject", "body"]}}},
    {"id": "urgent_move", "op": "file.move@1", "args": {
      "file": {"$ref": "inputs.file"}, "to_folder": {"$template": "{nodes.classify.category}/urgent"}}},
    {"id": "normal_answer", "op": "llm.write@1", "args": {
      "instructions": "Draft a reply to this message. Write a helpful support reply: acknowledge the issue, say the team is looking into it and will reply, and ask for any details that are missing. Do not commit to refunds, fixes or deadlines, do not state facts you were not given, and do not mention these instructions.", "context": {"message": {"$ref": "nodes.read.text"}},
      "schema": {"type": "object", "properties": {"subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["subject", "body"]}}},
    {"id": "normal_move", "op": "file.move@1", "args": {
      "file": {"$ref": "inputs.file"}, "to_folder": {"$ref": "nodes.classify.category"}}},
    {"id": "report", "op": "report.render@1", "args": {
      "format": "markdown", "title": {"$template": "Triage: {nodes.read.name}"},
      "sections": [
        {"heading": "Summary", "value": {"$ref": "nodes.summary.text"}},
        {"heading": "Keywords", "value": {"$ref": "nodes.keywords.keywords"}},
        {"heading": "Classification", "value": {"$ref": "nodes.classify"}},
        {"heading": "Filed in", "value": {"one_of": [{"$ref": "nodes.review.path"}, {"$ref": "nodes.urgent_move.path"},
                                                     {"$ref": "nodes.normal_move.path"}]}},
        {"heading": "Draft answer", "value": {"one_of": [{"$ref": "nodes.urgent_answer"}, {"$ref": "nodes.normal_answer"}],
                                              "else": "Needs manual review."}}]}},
    {"id": "deliver", "op": "file.deliver@1", "args": {
      "name": {"$template": "triage-{nodes.read.stem}.md"}, "content": {"$ref": "nodes.report.content"}}}
  ],
  "control": {
    "start": "read",
    "next": {"read": ["summary", "keywords", "classify"],
             "urgent_answer": ["urgent_move"], "normal_answer": ["normal_move"],
             "review": ["report"], "urgent_move": ["report"], "normal_move": ["report"],
             "report": ["deliver"]},
    "after_all": [{"from": ["summary", "keywords", "classify"], "to": "route"}]
  },
  "outputs": {"summary": {"$ref": "nodes.summary.text"}, "classification": {"$ref": "nodes.classify"}},
  "finish": {"deliver": {"status": "completed", "outputs": {"report": {"$ref": "nodes.deliver.artifact"}}}}
}
```

## 10. Testing your pipeline

1. **Check the file.** `/pipeline check --from FILE.json` runs the same checks as `create`
   plus what this chat can do now (for example, whether it may deliver files). It saves
   nothing and asks for nothing. On success it prints
   `OK: N nodes, R routes, model in M nodes, changes files in F`. Otherwise it prints each
   problem as `path: message (hint) [code]`; the [error table](#8-common-errors) says what to do.
2. **Import it.** `/pipeline create NAME --from FILE.json` shows a preview. You approve it
   once and it is saved.
3. **Run it.** `/pipeline run NAME key=value ...` runs it in this chat. A `file` input takes
   an attachment id (`file=a2`) or a path in the chat folder (`file=inbox/mail.txt`).
4. **Look at the run.** `/pipeline runs` lists runs. `/pipeline trace RUN` shows every
   node's status and time and the route taken. `/pipeline trace RUN classify` shows that
   node's input and output, which is where to look when a route surprises you.
5. **Change it.** `/pipeline edit NAME --from FILE.json` saves a new revision after a diff.

## 11. Let the designer write it

You don't have to write the JSON yourself. Describe the pipeline and the built-in designer
agent writes it:

```
/pipeline create inbox-triage -- read a customer message, summarise it, classify it and file it
/pipeline edit inbox-triage -- also deliver a report of the classification
```

The designer works in its own thread. It checks its pipeline against the same rules as
`/pipeline check` and fixes what they report, submitting at most three times. You then see
the usual preview (a diff for `edit`) and approve it before anything is saved. Ctrl+C stops
the design and saves nothing. A design is one turn in `/runs`, so you can see its steps and
tokens. If you have your own agent named `pipeline-designer`, rename it; the built-in one is
the one `/pipeline create` uses.

To use another LLM instead, see the next section.

## 12. Writing one with an LLM

[`PIPELINE-LLM.md`](PIPELINE-LLM.md) is one self-contained file you can paste, with your
request, into ChatGPT, Claude or a local model. It tells the model to answer with one JSON
object, lists every rule, and holds two complete examples. Save the reply as `FILE.json` and
run `/pipeline check --from FILE.json`. If it prints problems, paste them back to the model.

The second example, [`summarize-report`](summarize-report/pipeline.json), is a small linear
pipeline: read, then summarise and extract in parallel, then a report and delivery.

```json
{
  "schema_version": 1,
  "description": "Summarise a report, extract its title, author, date and topics, deliver it.",
  "inputs": {
    "file": {"type": "file", "required": true}
  },
  "nodes": [
    {"id": "read", "op": "file.read_text@1", "args": {"file": {"$ref": "inputs.file"}}},
    {"id": "summarize", "op": "llm.summarize@1", "args": {"text": {"$ref": "nodes.read.text"}, "max_chars": 1000}},
    {"id": "extract", "op": "llm.extract@1", "args": {
      "text": {"$ref": "nodes.read.text"},
      "instructions": "The title, author, date and main topics.",
      "schema": {"type": "object",
                 "properties": {"title": {"type": "string"}, "author": {"type": "string", "nullable": true},
                                "date": {"type": "string", "nullable": true},
                                "topics": {"type": "array", "items": {"type": "string"}, "max_items": 8}},
                 "required": ["title", "topics"]}}},
    {"id": "report", "op": "report.render@1", "args": {
      "format": "markdown", "title": {"$template": "Summary: {nodes.extract.title}"},
      "sections": [
        {"heading": "Summary", "value": {"$ref": "nodes.summarize.text"}},
        {"heading": "Author", "value": {"$ref": "nodes.extract.author"}},
        {"heading": "Date", "value": {"$ref": "nodes.extract.date"}},
        {"heading": "Topics", "value": {"$ref": "nodes.extract.topics"}}]}},
    {"id": "deliver", "op": "file.deliver@1", "args": {
      "name": {"$template": "summary-{nodes.read.stem}.md"}, "content": {"$ref": "nodes.report.content"}}}
  ],
  "control": {
    "start": "read",
    "next": {"read": ["summarize", "extract"], "report": ["deliver"]},
    "after_all": [{"from": ["summarize", "extract"], "to": "report"}]
  },
  "outputs": {"summary": {"$ref": "nodes.summarize.text"}, "topics": {"$ref": "nodes.extract.topics"}},
  "finish": {"deliver": {"status": "completed", "outputs": {"report": {"$ref": "nodes.deliver.artifact"}}}}
}
```
