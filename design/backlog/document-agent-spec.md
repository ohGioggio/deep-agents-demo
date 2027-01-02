# Document authoring and visual review for Deep Agents

**Status:** Proposed design for `ohGioggio/deep-agents-demo`  
**Audience:** Developers designing the agent workflow and its Python tools  
**Repository baseline:** [deep-agents-demo at 7962100](https://github.com/ohGioggio/deep-agents-demo/tree/79621002aff7cb3a68978a68cc7abdba4d43e3eb)

## 1. What the user should be able to do

A user can ask the assistant to create a Word document, spreadsheet, presentation or PDF, then refine it in a later conversation turn. The assistant can start from a blank file, an uploaded original, a versioned template or a previous delivery. The user can specify both content and appearance in ordinary language.

> “Open the sensor datasheet you delivered yesterday. In the electrical specifications table, change the input voltage from 2.8 V to 3 V. Keep the existing typography and table layout. Give me the revised Word file and a PDF, and tell me what changed.”

For this request, success means opening the exact version delivered in that chat, changing the intended cell, checking the rendered page and delivering two files derived from the same revision. The earlier Word file remains available. The change summary identifies the table, row and values. If both the module and a sensor have a matching input-voltage row, the assistant resolves that ambiguity before editing.

## 2. Who does what

| Component | Responsibility | Output |
|---|---|---|
| Main agent | Interpret the request, identify source deliveries, delegate a complete editing task, resolve content ambiguities with the user and deliver the results. | An assignment to the editor, then a user-facing answer and delivery receipts. |
| Document editor subagent | Inspect the source, choose actions, apply edits, review the affected pages and prepare the requested formats. One specialist covers all four formats so a Word-to-PDF task stays in one context. | Revision and export references, a concise change summary and any unresolved issues. |
| Python document engine | Validate typed JSON, resolve element IDs, operate the format-specific libraries, store revisions and render previews. | Files, structured results, images and actionable errors. |
| Tool adapters | Expose the engine as native Deep Agents tools initially. An optional MCP server exposes the same actions, schemas and results to other clients. | A transport-specific representation of the same operation. |

The main agent delegates an outcome such as “revise this datasheet and prepare Word and PDF.” The editor owns the inspection, editing and review loop. A request to deliver an already prepared export can go directly through the main agent.

## 3. How an editing task runs

1. **Resolve the source.** The runtime binds the task to the current user and chat. It opens an uploaded input or reads the requested delivered version from storage. For a new artifact, the editor selects a blank document or a versioned template.
2. **Inspect.** The editor requests an outline and retrieves only the relevant section, slide, sheet or form. Inspection returns element IDs, surrounding labels and the effective styles needed for the edit.
3. **Apply.** The editor submits an ordered batch of typed actions against a known revision. The engine validates preconditions, applies the batch to a working copy and publishes a new revision on success.
4. **Review.** The editor requests a preview of the affected page or slide and examines the image. If the edit moved content across a page boundary, it also reviews the adjacent page. A correction creates another revision.
5. **Export and deliver.** The editor exports the reviewed revision. If PDF is a deliverable, it can preview the exact exported PDF bytes. The main agent sends each requested file and reports the outcome of each delivery independently.

## 4. Content, style and layout

The engine should support three scopes of customization. Inspection identifies which scopes an adapter supports for the selected element.

| Scope | Example | Expected behavior |
|---|---|---|
| Document style or theme | “Make all first-level headings dark blue.” | Update the named heading style. Preserve intentional local overrides unless the request explicitly includes them. |
| Reusable layout | “Place the product photo on the left and the specifications on the right. Give the photo 60% of the space.” | Resolve a named layout, bind existing content to its regions and calculate geometry from the available space, margins and gap. |
| Local override | “On slide 4 only, move the photo up 8 mm and keep it fully visible.” | Change that image's placement and fit policy. Other slides using the same layout retain their appearance. |

Dimensions should carry units in their field names, such as `gap_mm` and `font_size_pt`. A fit policy of `contain` preserves the whole image and its aspect ratio. A policy of `cover` fills the available region and permits cropping. The editor can query supported properties before choosing an action.

| Format | Content and layout controls | Review considerations |
|---|---|---|
| DOCX | Paragraph and character styles, tables, images, section margins and orientation, headers and footers. | Text flows across pages. A cell edit can change pagination. Mixed formatting or hyperlinks may require a text-span edit. |
| XLSX | Typed cell values, formulas, number formats, widths, heights, styles and print areas. | A print page can cover part of a sheet. Inspect cell values and formulas separately from visual formatting. |
| PPTX | Slide layouts, placeholders, editable text and shapes, image fit, and explicit positions and sizes. | Check alignment, overlap, cropping and text overflow on the affected slide. |
| PDF | Export a specific Office revision, create a fixed-layout PDF, or edit supported structures in an imported PDF, such as named form fields. | Advertise supported edits after inspection. A scanned page may have no editable text or form fields. |

## 5. Tool interface

These names define the proposed contract. The service owns file identities and resolves workspace paths internally. Agent responses carry references and compact summaries. Preview responses also carry image content.

| Tool | Typical input | Result |
|---|---|---|
| `artifact_create` | Format, optional template ID and template version | New artifact ID and initial revision |
| `artifact_import` / `artifact_open_delivery` | Uploaded file reference, or chat delivery name and version | Working artifact, source provenance, editable capabilities and any import-fidelity warnings |
| `artifact_inspect` | Artifact ID, revision, optional query or element ID | Outline, matching targets with context, current values and styles |
| `artifact_actions` | Format and target type, or an action name | Action description, input schema, example, preconditions, formatting effects and known limits |
| `artifact_apply` | Artifact ID, base revision, request ID and ordered operations | Committed revision and observed before/after changes, or a structured error |
| `artifact_preview` | Exactly one revision or export reference and a one-based page number | Rendered PNG plus source identity, page number, page count and renderer metadata |
| `artifact_export` | Artifact ID, exact revision and supported output format | Export reference, backend path, source revision and file digest |
| `artifact_history` / `artifact_diff` | Artifact ID and optional revision range | Revision history or a semantic comparison |
| `send_file` | Backend path produced by export | Existing main-agent delivery receipt and version in the chat |

### Example edit contract

Assume inspection of revision 7 returned `cell_84` at *Electrical specifications → Input voltage → Value*. The editor sends this request to `artifact_apply`:

```json
{
  "artifact_id": "sensor-datasheet",
  "base_revision": 7,
  "request_id": "edit-input-voltage-001",
  "operations": [
    {
      "op": "docx.set_cell_text",
      "target_id": "cell_84",
      "expected_text": "2.8 V",
      "text": "3 V",
      "style_policy": "preserve"
    }
  ]
}
```

The engine returns the actual change it observed:

```json
{
  "artifact_id": "sensor-datasheet",
  "revision": 8,
  "changes": [
    {
      "target_id": "cell_84",
      "location": ["Electrical specifications", "Input voltage", "Value"],
      "before": "2.8 V",
      "after": "3 V"
    }
  ]
}
```

Each action has one typed Python definition, for example a Pydantic model, and one registered handler. Both schema discovery and execution use that definition. For `docx.set_cell_text`, the catalog explains that `preserve` retains the existing formatting of a uniformly formatted cell. For a cell containing multiple styles or a hyperlink, the engine returns `rich_text_target` with a more precise supported action.

### Example layout operation

This operation can appear inside the same `artifact_apply` envelope for a presentation. The editor first obtains the slide and element IDs from inspection.

```json
{
  "op": "pptx.set_layout",
  "target_id": "slide_04",
  "layout": "two_columns",
  "column_weights": [0.6, 0.4],
  "gap_mm": 8,
  "regions": {
    "left": {"element_id": "product_photo", "fit": "contain"},
    "right": {"element_id": "specifications_table"}
  }
}
```

## 6. Visual review with `artifact_preview`

A visual review answers questions a structural inspection cannot. A table can contain the correct value while its last row spills onto a nearly empty page. A slide can contain the right photo while cropping out the component the user wanted to show.

To review a working revision, the editor sends:

```json
{
  "source": {"artifact_id": "sensor-datasheet", "revision": 8},
  "page": 2
}
```

To review the exact PDF intended for delivery, it sends:

```json
{
  "source": {"export_id": "datasheet-r8-pdf"},
  "page": 2
}
```

The result contains an image block that a vision-capable model can inspect directly, plus structured metadata with the resolved source reference, SHA-256 of the source bytes, requested page, total page count, image dimensions and renderer. Errors such as `page_out_of_range` or `renderer_unavailable` identify the corrective action. The editor reports visual review as pending if it cannot see the rendered page.

For a local Python deployment, LibreOffice can render Office inputs to PDF and Poppler can rasterize the selected page. XLSX follows print pagination and PPTX follows exported slide order. Rendering quality depends on the renderer and fonts. A preview is read-only and does not increment a working revision or create a chat delivery.

## 7. Revision history and recovery

- **Working revisions.** Each successful batch records its parent, actor from the runtime, request ID, actual changes and resulting file digest. If any operation fails, the previous revision remains current.
- **Concurrent edits and retries.** A stale base revision returns `revision_conflict` with the current revision. Replaying the same request ID and payload returns the original result, including after a lost response. Reusing an ID with different content returns an error.
- **Delivered versions.** A chat delivery records the artifact revision and export digest alongside its delivery version. Word delivery v2 and PDF delivery v1 can both refer to working revision 8. If only one delivery succeeds, the main agent can retry the outstanding export.
- **Imported originals.** Keep the original bytes. Surface unsupported features before an edit that could discard them. When a user supplies an externally edited file, resolve its targets again before applying a saved operation.
- **Word Track Changes.** The service history supports comparisons across all formats. Native Word revisions that a recipient can accept or reject are a separate DOCX capability and should appear in the catalog only when supported.

## 8. Integration with the existing repository

Paths below are relative to `src/deep_agents_demo/`. The baseline column describes the referenced upstream commit. The proposal column describes the intended changes.

| Integration point | Baseline | Proposal |
|---|---|---|
| `features/documents/` and `features/artifacts/` | The documents feature exposes indexed retrieval through `search_docs`. | Add a sibling artifacts feature for editing, inspection, rendering and export. |
| `startup/runtime.py`, `core/feature.py` and `core/assembly.py` | Startup gathers features. Ordinary feature tools enter the main tool list. Subagent definitions support tool allowlists. | Register the new feature and scope editorial tools to the specialist in both delegated tasks and standalone workers. Preserve disabled-tool settings. |
| `seed/agents/document-editor.md` | The project loads Markdown subagent definitions with YAML frontmatter. | Declare the specialist's purpose, tools and instruction to review changed pages before reporting completion. |
| `features/files/` and `persistence/outputs.py` | `send_file` validates deliveries, and `OutputStore` retains delivered versions. The baseline handles text and image formats. | Add binary validation for Office and PDF, connect delivery metadata to working revisions and route document comparisons to semantic diffs. |
| `ui/cli/repl.py` | The CLI supports image attachment and lists delivered files. | Add document attachment and expose meaningful comparisons through the existing file workflow. |

Start with native Python tools so the first end-to-end test runs inside the existing harness. The optional MCP adapter can subsequently publish the same catalog and structured contracts. Both adapters should resolve the same source revision and produce equivalent files and preview metadata.

## 9. Acceptance criteria and delivery order

| Scenario | Pass condition |
|---|---|
| Create and deliver | Create a DOCX from a named template. Deliver Word and PDF, each linked to the reviewed working revision. |
| Resume a previous delivery | Reopen the earlier delivery in a later session, edit one cell and retrieve both the original and revised versions. |
| Preserve or intentionally change style | A value-only edit preserves formatting. A slide-specific layout override affects only the selected slide and retains the image aspect ratio requested. |
| Review the actual output | The editor receives the requested page image and its source identity. After an edit, the final preview refers to the revised source. An unavailable renderer yields an explicit review status. |
| Handle ambiguity and retries | An ambiguous target produces candidate locations. A failed batch leaves the working revision intact. Repeating a successful request yields one revision. |
| Respect format semantics | Excel currency formatting preserves the numeric value. PPTX layout edits preserve editable elements. A PDF form edit updates only the requested field. |

The first milestone is the datasheet workflow from Section 1, including visual review and reopening a delivery in a later session. The second adds XLSX operations and PPTX layout controls. Subsequent increments cover direct editing of supported PDF structures, fixed-layout PDF creation and the optional MCP adapter.
