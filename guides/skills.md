# Skills and tools

Skills are Markdown instructions the agent loads when a task needs them; this guide covers them and how to turn tools off.

Ask in the chat:

```text
Create a skill called greeting-style: greet me briefly, then ask how you can help.
```

Approve the change, and the skill is there from your next message.

A skill is a `SKILL.md` with a `name` and a `description` in its frontmatter. The
agent sees the descriptions and reads a skill's full text when a task matches.

| Skill | Used for |
| --- | --- |
| [`scene-planning`](../src/deep_agents_demo/seed/skills/scene-planning/SKILL.md) | Example: planning a 3D scene step by step with to-dos, catalog lookups, budget checks and a saved proposal |
| [`sandbox`](../src/deep_agents_demo/seed/sandbox-skills/sandbox/SKILL.md) | Working inside OpenShell: the image, installing packages with uv, headless plots, policy denials. Offered only when `SANDBOX_PROVIDER=openshell` (elsewhere it would mislead the agent) |

- **Seeded once.** On start, the demo copies `src/deep_agents_demo/seed/` into
  `demo_workspace/`, adding missing files and keeping your edits. A file you
  never edited is upgraded when the seed changes.
- **Add your own by hand.** Create `demo_workspace/skills/<name>/SKILL.md`, with
  the folder name matching `name:`.
- **Reloaded on every message,** so a new or edited skill is seen from your next
  message, in old chats too.
- **Local even with a sandbox.** Skills are read from your machine through the
  `/instructions/` route; they are never copied into the sandbox.

## Skills the agent writes, with your approval

<p align="center">
  <a href="../assets/skills.svg"><img src="../assets/skills.svg" width="100%" alt="Skills: the agent proposes a change, you approve or reject it, and the skill store saves a new version. The agent loads your own skills, the ones installed from the marketplace and the seeded examples; on a name clash yours win. You can publish a skill to the marketplace and install others."/></a>
</p>

Ask the agent to create, update, remove, import or restore a skill, and it uses a
skill tool. Each change pauses the chat until you decide:

```text
Skill change requested: CREATE 'greeting-style' (user: demo-user), new, v1
  Instructs the agent to greet the user briefly and then ask how it can help.
  Changes: +14 lines, -0 lines · files: SKILL.md
  Checks: format OK · no credentials found
[a]pprove  [r]eject (with a reason)  [d]iff  [f]ull file >
```

| Tool | What it does |
| --- | --- |
| `create_skill` | A new skill: name, description, instructions, optional extra files and the tools it uses |
| `update_skill` | Change only what you ask: description, instructions, files, tools |
| `remove_skill` | Remove a skill; its history is kept |
| `import_skill` | Import a `SKILL.md`, or the folder holding one, from your machine |
| `restore_skill` | Bring back an earlier version |
| `publish_skill` | Share one of your skills in the marketplace |
| `install_skill` / `uninstall_skill` | Activate or deactivate a marketplace skill for you |
| `browse_marketplace` | Search the marketplace catalogue (read-only) |
| `list_skills` | Your own and installed skills, with versions (read-only) |
| `skill_history` | List a skill's versions (read-only) |

- **Only on request, always approved.** The agent uses these tools only when you
  ask, and every change (all but the three read-only tools) waits for your
  approval, also when a subagent makes it. With `--prompt` there is nobody to
  ask, so changes are refused.
- **Checked before you see it.** Skills are validated with Deep Agents' own rules
  (name format, matching folder, frontmatter). A skill holds text files only, at
  most 50 and 1,000,000 characters, with names that work on Windows too. A change
  that fails, or that contains a concrete credential (an API key, a private key,
  a password in a URL), is rejected without asking, and the agent is told why.
  Wording such as "the token is rotated every 90 days" only adds a warning: you
  decide.
- **What you approve is what is saved.** If the change is different by the time
  it runs, nothing is saved; ask for the change again. Invisible characters are
  spelled out in the approval.
- **Versioned.** Every saved change is a new version in `data/skills.sqlite`;
  removing and restoring add versions too, so nothing is lost.
- **No back door.** The agent's file tools can read skill folders but not write,
  edit or delete in them.
- **Per user.** Your skills live in `demo_workspace/user-skills/<user>/` and your
  installed ones in `demo_workspace/installed-skills/<user>/`. Both follow the
  database, on start and after every change, so edit these through the agent, not
  by hand. A skill that can't be written there (for example while one of its
  files is open) is skipped with a warning and tried again at the next change or
  start; the others are written all the same.

### The marketplace

A shared catalogue of skills. A marketplace skill is active only for users who
install it, and an installed skill follows the latest marketplace version.
`create_skill`, `update_skill`, `remove_skill`, `import_skill`, `restore_skill`
and `skill_history` take `scope="marketplace"` to work on the catalogue (the
approval then says "marketplace, shared with everyone"). The same name can exist
in several places: your own skill overrides an installed one, which overrides a
seeded example. A skill removed from the marketplace disappears for everyone who
installed it, and `list_skills` says so. `--user` is a name, not a login, so in
this demo anyone can propose marketplace changes: approval is the gate.

Known limit: publishing or updating with unchanged content of your own can still
replace a newer marketplace version. The history keeps both.

Design notes: [agent-written skills](../design/specs/2026-11-10-agent-written-skills-design.md).

## Tools: the registry and DISABLED_TOOLS

[`core/tools.py`](../src/deep_agents_demo/core/tools.py) keeps a registry of every
tool the agent can have: Deep Agents' built-ins (files, shell, planning,
delegation) and each feature's tools. It is for the code and its configuration:
there is no chat command to list or switch tools.

```dotenv
DISABLED_TOOLS=execute,delete
```

- **Turned off means hidden and refused,** for the main agent and every subagent.
  `ls`, `read_file` and `write_todos` can't be turned off (skills and planning
  need them), and an unknown name prints a warning at start-up.
- **No shell detour.** With `delete` off, `execute` also refuses commands that
  delete files (`rm`, `rmdir`, `unlink`, `shred`, `find -delete`, `git rm` and
  `git clean`, Python's `os.remove` and `shutil.rmtree`, and others). It is a
  safety net, not a wall: a program name built from a variable or a glob is not
  read, so turn off `execute` too for a hard guarantee.
- **Skills declare their tools** under `allowed-tools` in `SKILL.md`, which
  `create_skill` and `update_skill` fill from their `tools` argument. Only tools
  in the registry are accepted (the agent can't create tools); an imported skill
  that lists other tools gets a warning in the approval.
- **Skill-only tools stay out of the way.** A feature can hide its tools until the
  agent reads a skill that lists them. The example catalog tools appear once the
  agent opens `scene-planning`.
- **Conflicts are explained.** If a skill needs a turned-off tool, the agent is
  told, so it says which tool is off instead of working around it.

Which actions ask you first is in [guardrails](guardrails.md).
