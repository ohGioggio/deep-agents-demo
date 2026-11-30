# Per-chat folders, kernel-isolated — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Each chat works in its own sandbox folder `/sandbox/<user>/<chat>/`. Every sandbox file operation and `execute` runs inside a Landlock jail confined to that folder. The local `/instructions/` route shows only shared folders and this user's own.

**Architecture:**
- Task 1 adds `ChatScope`, the inline Landlock jail and a jailed `OpenShellBackend`, plus the `SANDBOX_ISOLATION` setting.
- Task 3 adds a path-filtering wrapper for local files. It is independent of Task 1, so they run in parallel.
- Task 2 wires the scope into the runtime and chat commands, adds the per-call prompt naming the folder, and updates the skill.
- The controller then updates the README and runs a live two-user, two-chat check.

**Tech Stack:** Python 3.13, deepagents 0.7 (BaseSandbox, FilesystemBackend, CompositeBackend), LangChain AgentMiddleware, openshell SDK, ctypes Landlock, unittest.

**Spec:** `design/specs/2026-11-25-chat-folders-design.md`

## Global Constraints

- Commit messages: ONE line, no trailer (never `Co-Authored-By`).
- Never read, print or edit `.env`. Tests offline. Full suite: `uv run --no-sync python -m unittest discover -s tests` must be OK.
- Setting `SANDBOX_ISOLATION`: `chat` (default) or `none`. It is a field `isolation: str = "chat"` on `config.SandboxSettings`; any other value is a config error.
- Chat folder: `f"{root}/{user_folder}/{chat}"` with root `/sandbox` (the configured openshell workdir).
  - `user_folder = safe_folder_name(user)`, from `deep_agents_demo.persistence.files`.
  - When that differs from `user`, append `"-" + sha1(user.encode()).hexdigest()[:6]`, so look-alike names never share a folder.
  - `chat` is the chat name as is; it is already validated.
- Jail rules:
  - read-write: the chat folder, `/tmp`, `/sandbox/.cache/uv` (the uv cache; set `UV_CACHE_DIR` to it);
  - read-only: `/usr`, `/lib`, `/lib64`, `/etc`, `/bin`, `/proc`, `/dev`, `/run/openshell-supervisor-ca`.
  - Paths that don't exist are skipped.
- Jailed environment: `UV_PYTHON=/usr/bin/python3`, `UV_NO_CONFIG=1`, `UV_CACHE_DIR=/sandbox/.cache/uv`, `HOME` = the chat folder.
- Errors, exactly:
  - no Landlock: `"This sandbox can't isolate chats (Landlock unavailable). Set SANDBOX_ISOLATION=none to share one folder."`
  - Daytona with isolation `chat`: `"Daytona can't isolate chats yet. Set SANDBOX_ISOLATION=none to use it shared."`

## Review Focus

1. A command or path containing quotes, `$()`, newlines or `--` must reach the jail as data, never as shell syntax of the outer command. Test in Task 1.
2. `/rename` and `/delete` while the sandbox is unreachable: the chat operation still succeeds locally, and the folder failure is reported, not raised. Test in Task 2.
3. A swarm worker or room participant runs in the same chat. It must get the same folder and the same jail, never the sandbox root. Test in Task 2.
4. `/instructions/uploads/../uploads/bob/x.png`, `/instructions/user-skills/./bob/...`, and other `..` or `.` tricks must be refused, as for a missing file. Test in Task 3.
5. `SANDBOX_ISOLATION=none` must behave exactly like v0.4.1: working directory `/sandbox`, no jail. Test in Task 1.

---

### Task 1: Jail, ChatScope and the jailed OpenShell backend

**Files:**
- Create: `src/deep_agents_demo/features/sandbox/scope.py` (`ChatScope`, `chat_folder`)
- Create: `src/deep_agents_demo/features/sandbox/jail.py` (`JAIL_PROGRAM`, `jail_command`, `PROBE_PROGRAM`)
- Modify: `src/deep_agents_demo/features/sandbox/openshell.py`, `features/sandbox/providers.py` (`_openshell`, `_daytona`), `src/deep_agents_demo/config.py` (setting + env parsing, like the other sandbox settings)
- Test: `tests/test_sandbox_jail.py`, plus the existing openshell/provider/config tests

**Interfaces:**
- Produces:
  - `ChatScope(user: str, chat: str)`: a mutable dataclass with `.user` and `.chat`, and `.folder(root: str) -> str`.
  - `chat_folder(root, user, chat) -> str`, per the Global Constraints.
  - `jail_command(command: str, folder: str) -> str`: one bash command line that runs `python3 -c <JAIL_PROGRAM> <folder> <command>`, every argument `shlex.quote`d. The program restricts itself with Landlock (rules per Global Constraints), sets the env, then `os.execvpe("bash", ["bash", "-c", command], env)`. If any Landlock step fails, it prints the no-Landlock error to stderr and exits 126.
  - `OpenShellBackend(session, *, workdir="/sandbox", default_timeout=120, scope: ChatScope | None = None, isolation: str = "none")`:
    - with `isolation == "chat"` and a scope, every `_exec` used by `execute`, `upload_files` and `download_files` (and so every BaseSandbox file op) runs `jail_command(command, folder)` with `workdir=folder`;
    - `maintenance(command) -> result` runs unjailed with `workdir=self._workdir`;
    - `ensure_folder()` (unjailed `mkdir -p` of the current chat folder, once per folder per connection) runs before each jailed command;
    - `landlock_ok()`: a cached probe via `maintenance` of `python3 -c PROBE_PROGRAM`, which prints the ABI. If it's below 1, jailed calls return `ExecuteResponse(output=<no-Landlock error>, exit_code=1)`, and uploads and downloads return errors.
    - `workdir_now() -> str`: the current chat folder, or `self._workdir` when isolation is `none`.

- [ ] **Step 1: Failing tests.**
  - `chat_folder` for "alice"/"c1" gives `/sandbox/alice/c1`; for "bob!"/"c1" it gives `/sandbox/bob_-<6 hex>/c1` (whatever `safe_folder_name("bob!")` returns, plus the suffix); "bob!" and "bob?" get different folders.
  - `jail_command` with a command containing `'`, `"`, `$(rm -rf /)`, a newline and `--`: `shlex.split` of the result gives the exact original command as the last argument and the folder as the one before it.
  - `JAIL_PROGRAM` compiles (`compile(JAIL_PROGRAM, "jail", "exec")`) and names every read-only path in the constraints.
  - With a fake session recording `exec` calls:
    - isolation `chat`: `execute("ls")` sends `["bash", "-c", <jail_command("ls", folder)>]` with `workdir=folder`, after one unjailed `mkdir -p` for that folder;
    - switching `scope.chat` changes the folder on the next call;
    - isolation `none`: exactly today's call (`["bash", "-c", "ls"]`, `workdir="/sandbox"`);
    - a probe returning "0": `execute` returns exit 1 with the exact no-Landlock text, and the agent command is never sent.
  - `_daytona` with isolation `chat` raises `ValueError` with the exact Daytona text when connecting (or at setup, whichever the code path allows; the test asserts the message).
  - Config: `SANDBOX_ISOLATION` unset gives "chat"; "none" gives "none"; "x" is a config error.
- [ ] **Step 2: Run them, confirm they fail.**
- [ ] **Step 3: Implement.**
  - Base the Landlock code on the spike (ABI probe via syscall 444 flag 1; `handled_access_fs` = all rights for the ABI; directory rules only; `PR_SET_NO_NEW_PRIVS`; `restrict_self`).
  - `providers._openshell` takes a `scope` (new keyword argument through `make_backend(..., scope=None)`) and passes it and `settings.isolation` to the backend.
  - `Remote.workdir` stays the configured root.
- [ ] **Step 4: Run the focused tests, then the full suite.** Expected: OK.
- [ ] **Step 5: Commit** `"Sandbox: per-chat folder jail (Landlock) for every OpenShell command, SANDBOX_ISOLATION setting"`.

---

### Task 2: Wire the chat scope into the runtime, prompt and chat commands

**Files:**
- Modify: `src/deep_agents_demo/startup/resources.py` / `startup/runtime.py` (create one `ChatScope(user, chat)` and pass it to `make_backend`)
- Modify: `src/deep_agents_demo/ui/cli/repl.py` (`_enter`, `rename`, `delete`)
- Modify: `src/deep_agents_demo/features/sandbox/feature.py` (prompt text; a middleware naming the folder)
- Modify: `src/deep_agents_demo/seed/sandbox-skills/sandbox/SKILL.md` ("your chat folder" wording), `startup/workspace.py` (SUPERSEDED: add the current skill hash)
- Test: the tests of each module touched

**Interfaces:**
- Consumes: Task 1's `ChatScope`, `OpenShellBackend.maintenance`, `workdir_now`, `make_backend(..., scope=)`.
- Produces: `ChatFolderPrompt(AgentMiddleware)`. Each model call appends one line to the system prompt: `f"Your working folder for this chat is {folder}. Keep every file there; other folders are not accessible."` (`folder` = `backend.workdir_now()`). The line is added only when isolation is `chat`.

- [ ] **Step 1: Failing tests.**
  - `_enter("c2")` sets `runtime.scope.chat == "c2"`.
  - `/rename c3`:
    - updates the scope;
    - calls `maintenance` with `mv -- <old folder> <new folder>` (quoted) when the old folder may exist;
    - reports, without raising, when maintenance raises or exits non-zero.
  - `/delete c1` calls `maintenance` with `rm -rf -- <folder of c1>` and reports failures the same way. It never deletes the user root or `/sandbox`: assert the path has exactly 4 segments and ends with the chat name.
  - The middleware appends the exact line with the current folder, and the folder follows a `scope.chat` change between two calls.
  - The sandbox feature prompt no longer tells the agent to keep files under `/sandbox` when isolation is `chat`; it says to use the chat folder named in the prompt.
  - The skill text says "your chat folder" in the recipes (the `cd /sandbox && ...` lines become `cd <your chat folder> && ...`). The old skill hash is in SUPERSEDED.
  - A swarm worker built by the worker factory gets the same backend object, so the same scope: assert the identity.
- [ ] **Step 2: Run them, confirm they fail.**
- [ ] **Step 3: Implement.** Find where the runtime knows the starting chat (the `--thread` argument) to create the scope. In local mode (no sandbox) the scope still exists; Task 3 uses it.
- [ ] **Step 4: Run the focused tests, then the full suite.** Expected: OK.
- [ ] **Step 5: Commit** `"Chats: each chat works in its own sandbox folder; rename and delete move or remove it; the prompt names the folder"`.

---

### Task 3: Local files: only shared folders and this user's own

**Files:**
- Create: `src/deep_agents_demo/features/sandbox/local_filter.py` (`UserScopedBackend`)
- Modify: `features/sandbox/providers.py` `make_backend` (wrap the local `FilesystemBackend` for the `/instructions/` route, and for local mode)
- Test: `tests/test_local_filter.py`

**Interfaces:**
- Produces: `UserScopedBackend(inner, user_folder: str)`.
  - It implements the deepagents BackendProtocol methods the app uses (ls_info/ls, read, write, edit, grep/grep_raw, glob/glob_info, upload_files, download_files; check `deepagents/backends/protocol.py` for the exact names in this version) by delegating to `inner` after a path check.
  - Allowed top folders:
    - shared: `skills`, `sandbox-skills`, `memories`, `agents`;
    - per-user (only `<top>/<user_folder>/...`): `user-skills`, `installed-skills`, `uploads`, `rooms`.
  - Everything else is refused as not found: other top folders, other users' folders, the root listing beyond the allowed tops.
  - Paths are normalised with `posixpath.normpath` before checking. Anything that normalises outside the root, or into another user's folder, is refused.
  - `ls` of the root shows only the allowed tops; `ls` of a per-user top shows only the user's folder.
  - `grep` and `glob` results are filtered to allowed paths.
- `user_folder` comes from `uploads.safe_folder_name(user)`, the same name the existing uploads use, so attached images keep working.

- [ ] **Step 1: Failing tests,** on a temp workspace with folders for alice and bob:
  - alice can read `/uploads/alice/x.png` and `/skills/s/SKILL.md`;
  - she can't read `/uploads/bob/x.png`, `/uploads/alice/../bob/x.png` or `/user-skills/./bob/s/SKILL.md`;
  - `ls /` lists only the allowed tops; `ls /uploads` lists only `alice`;
  - `glob("**/*.png")` returns only alice's files; `grep` finds nothing in bob's;
  - writes into bob's folder fail.
- [ ] **Step 2: Run them, confirm they fail.**
- [ ] **Step 3: Implement,** and wire it in `make_backend` for the `/instructions/` route and for the local (`none`) provider.
- [ ] **Step 4: Run the focused tests, then the full suite.** Expected: OK.
- [ ] **Step 5: Commit** `"Local files: the agent sees shared folders and only this user's own"`.

---

After the tasks, the controller:
- updates the README: the sandbox section, the setting table, the old-files note, and Daytona;
- runs the live check: two users × two chats in the real sandbox, the file tools and `execute` trying to cross over, and `uv run --with` in a chat folder.
