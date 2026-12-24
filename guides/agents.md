# Subagents, plans, rooms and swarms

The agent can hand work to other agents: one at a time, step by step with review, in a discussion, or in parallel.

```text
/room critic general-purpose -- Should we cache the catalog?
```

## Your own agents, in Claude Code's format

The agent hands work to subagents with `task`. Besides `general-purpose` and
`researcher`, you can define your own as Markdown files, in the same format as
Claude Code's `.claude/agents/`, so files move both ways:

```markdown
---
name: critic
description: Finds weaknesses in a plan, design or piece of writing.
tools: Read, Grep, Glob
model: inherit
---
You are a sharp, fair critic. ...
```

Ask for one by name ("have the critic review this plan") or let the agent pick by
its description. `/agents` lists them; `general-purpose` and `researcher` are
only named in a note below the list unless you replace them.

- **Where they live.** `demo_workspace/agents/` (seeded with this `critic`), plus
  any folders in `AGENT_DIRS`, for example your `~/.claude/agents`. Subfolders are
  scanned; `README.md` files are skipped. On a name clash `demo_workspace/agents/`
  wins over `AGENT_DIRS`, which win over the built-ins, so you can replace
  `general-purpose`, `researcher`, `reviewer` or `moderator` with your own. Files
  are loaded when the demo starts; the agent can read the workspace folder but not
  change it.
- **Tools.** Claude Code names are translated: `Read` to `read_file`, `Write` to
  `write_file`, `Edit` and `MultiEdit` to `edit_file`, `Bash` and `PowerShell` to
  `execute`, `Grep`, `Glob` (also gives `ls`), `LS`, `TodoWrite` to `write_todos`.
  This agent's own tool names work too. No `tools` means the main agent's tools
  (not the ones that start plans, rooms or swarms, or deliver files);
  `disallowedTools` removes some. Tools that don't exist here are reported at
  start, and `Agent`/`Task` are dropped (subagents can't start subagents).
- **Model.** `inherit` or none uses your model; `sonnet`, `opus`, `haiku`, `fable`
  or a `claude-...` id also falls back to it (with a note); any other id is used
  on the same endpoint and key.
- **Also honoured:** `skills` (pinned into the agent's context when it starts),
  `maxTurns` (lowers the call limit), `permissionMode: plan` (read-only). Other
  Claude Code fields (`hooks`, `mcpServers`, `memory`, `isolation`, ...) are kept
  in the file but ignored, with a note.
- **Same rules as the main agent.** Approvals, [guardrails](guardrails.md),
  `DISABLED_TOOLS` and the sandbox skill rule apply inside every subagent;
  `permissionMode` can't loosen them.
- **Call limit.** Each run makes at most `SUBAGENT_MAX_CALLS` (25) model calls,
  counted across approval pauses; then it hands back what it has, marked partial.
- **At most `SUBAGENT_MAX_PARALLEL` (3) `task` calls run at once;** extra ones
  wait. They share the request limit, so on NVIDIA's free tier parallel work
  overlaps rather than multiplies speed.
- **Built-ins:** `reviewer` (checks a plan step, read-only) and `moderator` (runs
  rooms).

## Agents the agent writes, with your approval

Ask for a new agent ("create an agent called tester that writes unit tests, with
read and write tools only") or a change to one, and the agent uses an agent tool.
Like [skill changes](skills.md), each one pauses for your decision:

```text
Agent change requested: CREATE 'tester' (user: demo-user), new, v1
  Writes unit tests for a module.
  Tools it uses: read_file, write_file
  Changes: +7 lines, -0 lines · files: agent.md
  Checks: format OK · no credentials found
[a]pprove  [r]eject (with a reason)  [d]iff  [f]ull file >
```

| Tool | What it does |
| --- | --- |
| `create_agent` / `update_agent` | Name, description, instructions, and optionally tools, model and skills; an update changes only what you ask |
| `remove_agent` / `restore_agent` | Remove (history kept) or bring back an earlier version |
| `import_agent` | Import one Claude Code agent file from your machine (from a folder, one file at a time) |
| `publish_agent` / `install_agent` / `uninstall_agent` | Share in the agent marketplace, or activate one for you |
| `list_agents`, `agent_history`, `browse_agents` | Read-only views |

Your own agents are scope `user`; `scope="marketplace"` works on the shared
catalogue.

- **Saved as versions** in `data/agents.sqlite`, one Claude Code–format file per
  version; remove and restore add versions. What you approve is what is saved: if
  the change is different by the time it runs, nothing is saved.
- **Checked before you're asked:** the file must load, the tools you name must
  exist (the agent can't create tools), and no credentials. Unusable changes are
  rejected with the reasons.
- **Available without a restart.** A new agent can be used at once, with `task`
  and in rooms, plans and swarms, so "create these four experts and start a room"
  works in one message. A change to an existing agent applies from your next
  message. The chat says "Agents updated." after a change.
- **Precedence:** your own agents win over installed marketplace agents, which win
  over folder files, which win over the built-ins. `/agents` shows what overrides
  what. An installed agent follows the latest marketplace version.

Known limit: publishing or updating with unchanged content of your own can still
replace a newer marketplace version. The history keeps both.

## Plans with a reviewer on every step

For a long task, ask for subagent-driven execution ("do this with subagents, step
by step"). The agent writes the steps, each with the agent that should do it, and
hands them to `run_plan`. Then, one step at a time:

```text
[plan] step 1/3 - general-purpose      the worker does the step (fresh context)
[plan] step 1/3 passed review          the reviewer replied PASS
[plan] step 2/3 - tester
[plan] step 2/3 failed review (attempt 1/2): no test for empty input
[plan] step 2/3 - tester               the worker tries again, with the notes
[plan] step 2/3 passed review
```

- **Every step is reviewed** by `reviewer` (or your own agent of that name). A
  reply without a clear PASS counts as a fail.
- **A step that fails `PLAN_MAX_ATTEMPTS` (2) times** (failed review or error)
  asks `[r]etry  [s]kip  [x] stop`. With `--prompt` the plan stops.
- **Ctrl+C pauses after the current step:** type a note for the next step, `/stop`,
  or press Enter to go on. Press `Ctrl+C` again to stop at once.
- **A budget:** one plan may make `ORCHESTRATION_MAX_CALLS` (150) model calls; then
  you're asked to continue (another 150) or wrap up.
- **The same rules as everywhere:** workers and reviewers have their agent's tools,
  your approvals, guardrails and `DISABLED_TOOLS`, and can't start plans.
- **The outcome** lists each step as passed, skipped, failed or stopped, with the
  reviewer's notes; the agent reports it to you.

## Rooms: agents talk a question through

Start one with `/room critic tester -- Should we cache the catalog?`, or ask the
agent ("have the critic and the tester discuss X"). The `moderator` picks who
speaks next and what they should address, a round at a time, and ends the room
when positions stop changing or nothing new is said. Each participant first
answers alone, then speaks in rounds, and ends every turn with a `POSITION:` line
the moderator tracks:

<p align="center"><img src="../assets/room-preview.svg" width="100%" alt="A moderated room: two blind openings with the tools they used, the moderator schedules one round, each turn in its own box with a POSITION line, the summary, and the agent's answer"/></p>

- **Step in:** `Ctrl+C` pauses after the current turn. Type your own turn (the
  moderator takes it into account), `/end` for the summary now, `/stop` to end
  without one, or Enter to go on. `Ctrl+C` again stops at once.
- **Limits:** `ROOM_MAX_TURNS` (12) participant turns, and `ORCHESTRATION_MAX_CALLS`
  (150) model calls per room (then continue or wrap up). The summary is written
  even when the budget runs out; only a stop ends a room without one.
- **Participants** keep their own tools and your approvals, and the call limit
  applies to each turn. Each keeps one conversation for the room: its first turn
  sees the minutes and the latest `ROOM_RECENT_TURNS` (3) turns, word for word (a
  fixed format has no minutes, so it sees every earlier turn); later turns see the
  minutes and what was said since its own last turn.
- **The opening round** (`ROOM_OPENING_ROUND`, moderated format): every participant
  answers alone before the moderator's first call. The read-only participants open
  in parallel, up to `SWARM_MAX_PARALLEL` at a time, and their answers are shown
  after the wave in participant order, each with the tools it used; the others
  open one after another. An opening cut by the budget is shown as cut short.
- **The outcome** goes back to the agent: the summary (the answer, then open
  disagreements and next steps), the decision, dissent, actions, each
  participant's last position, and the calls and tokens used. The transcript is
  saved to `demo_workspace/rooms/<user>/`, with the outcome as JSON next to it.
- **When it's worth it:** when a second reader matters (review) or you want the
  disagreement made visible. For questions one agent answers in a few reads, a
  room costs about two and a half times the calls; see
  [evaluations](evaluations.md).

### Room formats

```text
/room critic tester general-purpose --format debate -- Should we cache the catalog?
```

The agent can pick a format too. `ROOM_FORMAT` sets the default. A wrong format
or participant count is refused before any agent runs.

| Format | Who speaks |
| --- | --- |
| `moderated` (default) | The moderator decides each round |
| `roundrobin` | Every participant in the order given, round after round |
| `debate` | Exactly three: the first argues for, the second against, the third judges last; the judge's first line is the decision (needs `ROOM_MAX_TURNS` of at least 3) |
| `redteam` | The first proposes, the others attack, the proposer answers, repeating |

The three fixed formats make no moderator calls until the summary. They end at
`ROOM_MAX_TURNS`, or earlier once positions stay the same over a full round.

## Swarms: independent tasks in parallel

When you ask ("check these three things in parallel and merge the results"), the
agent calls `run_swarm(goal, tasks, merge_with)`: the tasks run at the same time
on workers, and one agent (`merge_with`, default `general-purpose`) merges their
results into one answer. Give it only tasks that don't depend on each other.

<p align="center"><img src="../assets/swarm-preview.svg" width="100%" alt="A swarm: four worker steps run in parallel under run_swarm, one fails after a retry, the merge step combines the rest, and the answer names the task that failed"/></p>

- **Read-only workers.** A worker can use the read-only file tools and the lookup
  tools (documents and catalog, such as `search_docs`). It can't change files or
  run commands, and a call that needs your approval is refused, not asked. The
  merge runs with its own tools and your approvals.
- **Limits:** 2 to `SWARM_MAX_TASKS` (8) tasks, `SWARM_MAX_PARALLEL` workers at
  once (blank: `SUBAGENT_MAX_PARALLEL`). One `ORCHESTRATION_MAX_CALLS` (150)
  budget covers the whole swarm: when it runs out you are asked to continue or
  wrap up. A task cut short keeps its partial answer, and the merge names it. A
  task that fails is retried once, then reported; if every task fails, nothing is
  merged and the swarm ends `failed`. The merge runs even when the budget is
  spent, since it writes the answer.
- **Ctrl+C:** the first press starts nothing new, waits for the running workers,
  then asks `[g]o on, [m]erge now or [s]top`. Go on starts the rest; merge now
  merges what finished and marks the rest "not started"; stop ends without a
  merge. A second press stops at once and nothing is merged. The workers still
  running are abandoned: the chat says how many, and quitting drops them.
- **The report:** every swarm saves
  `demo_workspace/swarms/<user>/<time>-<id>-<goal>.md` (each task's agent, status
  and result, and the merged answer) and a `.json` copy. If the report can't be
  written, the outcome still comes back, with `report_error`.
- **When it's worth it:** when the tasks are really independent and big enough
  that running them side by side saves more than splitting and merging cost
  (eight folders took 61 s with three workers). For small questions the single
  agent is cheaper; see [evaluations](evaluations.md).
