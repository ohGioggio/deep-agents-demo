# Per-chat folders, isolated by the kernel — design (short)

Step 1 of 2. Step 2 (attaching any file, office/PDF to Markdown) builds on this folder.

## Why

Users and chats share one sandbox today. Every chat sees every other chat's files, which is why
`.venv` and `make_plot.py` carried over. Every user's agent can also open the others' local
uploads and skills through `/instructions/`, which maps the whole `demo_workspace/`. Attaching
files (step 2) makes this matter: a CSV given in one chat must not be readable from another chat
or by another user.

## Decided (user)

- Per-chat folders in the sandbox (option A); one sandbox per user stays a later upgrade.
- Enforced, not by convention. In the 2026-11-25 spike, a per-command Landlock ruleset inside the
  OpenShell sandbox confined a command to one folder, unprivileged; `uv run` still worked.

## Design

- **Chat folder:** `/sandbox/<user>/<chat>/`.
  - `<user>` is the user's safe folder name; look-alike names are separated with the `.owner`
    marker, as `data/outputs` does.
  - `<chat>` is the chat name, which is already restricted to letters, digits, `.`, `_` and `-`.
  - It is created on first use. It is the agent's working directory, and the system prompt names
    it on every model call (a small middleware), because the chat can change with `/switch`
    without rebuilding the agent.
- **One enforcement point.** The OpenShell backend runs every file operation and `execute` as a
  shell command (`OpenShellBackend._exec`). That covers read, write, edit, ls, grep, glob,
  upload/download and `send_file`'s download.
  - Each such command runs inside a Landlock jail for the current chat:
    - read-write: the chat folder, `/tmp`, `~/.cache/uv`;
    - read-only: `/usr`, `/lib`, `/lib64`, `/etc`, `/bin`, `/proc`, `/dev`,
      `/run/openshell-supervisor-ca`.
  - The jail is a short Python program (ctypes: `prctl(NO_NEW_PRIVS)`, `landlock_create_ruleset`,
    `add_rule`, `restrict_self`, then `exec bash -c <command>`).
    - It is passed inline with `python3 -c` on every call. No file in the sandbox holds it, so the
      agent cannot edit it.
    - The command and its allowed paths go in as arguments, shell-quoted.
  - The app's own maintenance commands (making the chat folder, `/sandbox clear`) run unjailed
    through a separate method that the agent's tools never reach.
- **If Landlock is missing:** probe once per connection.
  - Landlock missing (ABI < 1) → refuse agent commands with a clear error
    ("this sandbox can't isolate chats: Landlock unavailable"). Never run unconfined silently.
  - A setting `SANDBOX_ISOLATION=chat` (default) or `none` lets someone opt out explicitly. `none`
    restores today's behaviour: the whole `/sandbox` is shared, working directory `/sandbox`.
- **uv:** the jail hides `/sandbox/.venv`, so `uv` must not look for it.
  - Jailed commands get `UV_PYTHON=/usr/bin/python3` and `UV_NO_CONFIG=1` in their environment.
    `uv venv` and `uv pip` then work per chat.
  - The skill's recipes say "in your chat folder" instead of `/sandbox`. `uv run --with` stays the
    default.
- **The current chat** is one small object, `ChatScope(user, chat)`, owned by the runtime and
  updated on `/new`, `/switch` and `/rename`. The backend reads it on every call. Parallel workers
  of the same chat (swarm, rooms, subagents) share it.
- **Rename and delete.** `/rename` moves the chat's sandbox folder (`mv`, run unjailed).
  Deleting a chat removes its folder. Both are best effort, and a failure is reported.
- **Local `/instructions/` route.** It maps only the shared folders (`skills/`,
  `sandbox-skills/`, `memories/`, `agents/`) and this user's own folders under `user-skills/`,
  `installed-skills/`, `uploads/` and `rooms/`.
  - A path into another user's folder gets the same "not found" as a missing file.
  - This is a wrapper backend that checks paths, normalised so that `..` cannot escape. It is
    enforced in code; local files never go through a shell.
- **Local mode (no sandbox):** file tools are already limited to `demo_workspace`, and there is no
  `execute`. They get the same per-user filtering as `/instructions/` and a chat folder
  `demo_workspace/chats/<user>/<chat>/` as their working folder.
- **Daytona:** isolation is not implemented. With `SANDBOX_ISOLATION=chat`, Daytona refuses with
  the same clear error as missing Landlock. The README says to set `none` to use Daytona shared.
- **Existing files** in `/sandbox` stay where they are, outside every chat folder (the jail hides
  them). The README says how to move one into a chat folder, using `SANDBOX_ISOLATION=none`.

## Approaches considered

- One sandbox per user (container isolation): stronger between users, but the demo would have to
  create and start sandboxes per user, and chats of one user would still share. Kept for later.
- Path checks in our code only: they can't stop a shell (`cat ../../bob/...`). Not enough for
  `execute`.
- **Landlock per command plus filtered local routes (chosen):** the kernel enforces it, in the one
  sandbox we have, and the spike proved it.

## Calls I made (the user said "start implementing")

- Jail every sandbox file operation, not just `execute`: there is one enforcement point.
- Refuse rather than fall back when isolation is unavailable; an explicit `none` setting is the
  way out.
- The inline jail program, so the agent cannot tamper with it.
- `UV_PYTHON` / `UV_NO_CONFIG` for uv in the jail.
- Local mode gets per-user filtering and a chat folder.
- Daytona refuses unless `none`.
- Old `/sandbox` files are left in place.

## Tests

- **Unit:**
  - the jail command builder (quoting, paths, environment);
  - the `/instructions` filter (other users' folders, `..`, look-alike names);
  - `ChatScope` updates on new/switch/rename;
  - the prompt middleware naming the folder;
  - the settings.
- **Live, in the real sandbox:** two users × two chats. Each agent writes a file, then tries to
  read the others' files with `read_file` and with `execute` (`cat`, Python, `ls ..`). It must get
  its own and be refused the rest. `uv run --with` must work in a chat folder.
