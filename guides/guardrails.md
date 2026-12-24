# Guardrails: risky actions ask first

This guide explains which actions pause the chat for your yes or no, with the same prompt as skill changes.

```text
Risky action requested: execute
  Command: rm -rf build/
  Why it's flagged: deletes files recursively or without asking
[a]pprove  [r]eject (with a reason)  [d]iff  [f]ull file >
```

| Action | When it asks |
| --- | --- |
| `execute` | only for a command recognised as risky (below) |
| `delete` | always (removing a file or folder) |
| `forget` | always; the prompt shows the memory that would be removed |

- **Ordinary commands run freely:** `ls`, `python script.py`, `uv pip install …`, `git clone` and so on never ask.
- **Rejecting tells the agent why**, and it's told not to retry or work around it.
- **Subagents are covered too**, and with `--prompt` (nobody to ask) risky actions are refused.

## Risky commands

| Kind | For example |
| --- | --- |
| Deleting | `rm -rf`, `rm` fed by `xargs` or `find`, `find … -delete` |
| Git | `git push`, `git reset --hard`, `git clean -f`, `git branch -D`, `git checkout --` |
| Downloaded scripts | piping `curl` or `wget` into a shell or Python |
| Disks and files | `dd`, `mkfs`, `shred`, writing to a disk device |
| Processes and packages | `kill -9`, `pkill`, `killall`, uninstalling packages |
| Permissions and admin | `sudo`, recursive `chmod`/`chown`, `chmod 777` |

## How a command is recognised

There are two readings, and either one is enough:

1. **Text patterns** on the whole command, quoted text included. So a command that only *mentions* `rm -rf` inside quotes still asks.
2. **The programs it starts**, read the way a shell splits the command: quotes removed, each part of a chain or pipeline, and through `sudo`, `env`, `xargs`, `find -exec`, `bash -c` and the like. Options written apart or in another order are found too.

The text patterns are in [`features/guardrails/patterns.py`](../src/deep_agents_demo/features/guardrails/patterns.py) (add a line to `DANGER` to cover another command), and the reading in [`core/shell.py`](../src/deep_agents_demo/core/shell.py).

## Known limits

Guardrails are a safety net, not a shell. The [sandbox](sandbox.md) policy remains the real boundary.

- Only the command line is read, not what a script or program does once it starts.
- A command built while it runs (variables, wildcards) may not be recognised.
- A command handed to a shell in an indirect way may not be recognised.
- A very long command is read only in part.
- A very long line in the approval can wrap and look like several lines.

## Turning tools off

`DISABLED_TOOLS` removes tools from the agent altogether; see [skills and tools](skills.md).
