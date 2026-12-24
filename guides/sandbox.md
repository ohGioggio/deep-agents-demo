# Running code in a sandbox

This guide explains how to give the agent a shell on a separate machine or container, and what it can and can't reach.

The shortest setup, once the OpenShell sandbox [below](#openshell-local) exists:

```dotenv
SANDBOX_PROVIDER=openshell
OPENSHELL_SANDBOX_NAME=deep-agents-demo
```

With a sandbox the agent gets file tools and a shell: normal paths are inside the sandbox, `/instructions/` maps to the local skills and attached images, and `/chat-files/` to the chat's local folder. Commands time out after 120 seconds. The demo connects on the agent's first command or sandbox file operation, not when a chat starts, so chats that don't need it work with the sandbox offline. If it can't be reached then, the agent is told so instead of the chat failing.

| Provider | Runs on | Isolation |
| --- | --- | --- |
| `openshell` | your machine (Docker) | kernel-enforced policy in [`policy.yaml`](../policy.yaml) |
| `daytona` | Daytona cloud | Daytona's sandbox and network settings |

## Each chat has its own folder

With OpenShell and `SANDBOX_ISOLATION=chat` (the default), a chat works in `/sandbox/<user>/<chat>/`, for example `/sandbox/alice/parks/`. The prompt names the folder on every model call. Every sandbox command, from the file tools and from `execute`, is confined to that folder by Linux Landlock. The kernel enforces it, not the prompt: a command can't read or write another chat's or another user's folder.

- **A new chat starts clean.** Each chat also gets its own uv cache and `TMPDIR`, so the first `uv run --with ...` in a new chat downloads again.
- **Rename and delete follow the chat.** `/rename`, `/delete`, `--rename-thread` and `--delete-thread` move or remove the chat's sandbox folder and its local files. A folder already named like the new name blocks a rename, so a chat never adopts someone's leftover files. `/new NAME` refuses a leftover folder too; if the sandbox can't be checked (Docker off), it starts the chat and warns.
- **Names.** A user or chat name with a capital letter gets a short hash in its folder name (`Parks` becomes `Parks-1a2b3c`), so `Parks` and `parks` never share a folder, even on Windows. Lowercase names are unchanged.
- **`SANDBOX_ISOLATION=none`** keeps one shared folder (`/sandbox`) for every chat. Daytona can't isolate chats yet: with `SANDBOX_PROVIDER=daytona` the demo stops at startup unless you set `SANDBOX_ISOLATION=none`.

## What the agent sees locally

The agent's local files are limited, whatever the sandbox:

- **Shared folders:** `skills`, `sandbox-skills` and `agents` are read-only; `memories` is writable. Besides these, the agent sees only its own per-user folders, never another user's.
- **Per-chat files** are at `/chat-files/` for the agent, in `demo_workspace/chats/<user>/<chat>/` on disk. That is where Deep Agents puts large tool results and older conversation offloads, so they follow the chat.
- **Without a sandbox,** the agent works in `/chat-files/` too.
- **Old workspace files** in the root of `demo_workspace/` are not visible to the agent. There is no migration tool for local mode: move what you need into `demo_workspace/chats/<user>/<chat>/`.

## Known limits

- `/tmp` and `/dev/shm` are shared between chats.
- Landlock can't stop signals in this sandbox: a chat could stop another chat's process, though not read or change its files.
- Running command lines are visible across chats in `/proc`, so don't put secrets in command lines.
- `/memories` is shared and writable when memory falls back to a file (`MEMORY_ENABLED=false`), so every user shares that file.
- `--user` is a namespace, not authentication.
- Daytona is not isolated per chat.

## OpenShell (local)

[NVIDIA OpenShell](https://github.com/NVIDIA/OpenShell) runs the agent's commands in a local sandbox and enforces [`policy.yaml`](../policy.yaml) on every file access, process and network connection. The restrictions apply to the environment, not to the prompt, so a prompt-injected command still can't reach the network beyond what the policy allows.

The policy in this repo, tested against a live sandbox:

- **Denies all network access** except package installs from PyPI and `git clone` / `fetch` from GitHub. Uploads to PyPI and pushes to GitHub get a 403 from the OpenShell proxy.
- **Binds each rule to a program.** Only Python and uv can reach PyPI, and only Git's HTTPS helper can reach GitHub.
- **Enforces every rule.** Rules are set to `enforce`; OpenShell's default, `audit`, would only log violations.
- **Keeps your secrets out.** Commands run as a non-root user and see none of your host environment, so API keys in `.env` are not visible inside.

**1. Install the OpenShell CLI and start its gateway** (Linux or macOS; on Windows, see [below](#openshell-on-windows) first). The installer checks the release checksums, installs the CLI and starts the gateway on `https://127.0.0.1:17670`:

```bash
curl -LsSf https://raw.githubusercontent.com/NVIDIA/OpenShell/main/install.sh | sh
openshell status
```

**2. Build the sandbox image.** NVIDIA's default image has no Python or Git, and Deep Agents runs its file tools as `python3` scripts. The sandbox can't install them later (it isn't root, and the policy blocks package mirrors), so [`sandbox/Dockerfile`](../sandbox/Dockerfile) bakes in Python 3.12, Git and uv:

```bash
docker build -t deep-agents-demo-sandbox:0.1 sandbox/
```

**3. Create the sandbox** from that image, with the policy:

```bash
openshell sandbox create --name deep-agents-demo --from deep-agents-demo-sandbox:0.1 \
  --policy policy.yaml --detach
```

**4. Point the demo at it** in `.env` (the two lines at the top), then run as usual.

The demo attaches to the existing sandbox and never creates one, so it can't run in a sandbox that lacks the policy. A sandbox found in an error state (usually after Windows shuts down) is stopped and started once; your files are kept. With OpenShell active, the agent reads the seeded [`sandbox` skill](../src/deep_agents_demo/seed/sandbox-skills/sandbox/SKILL.md) before its first command: it covers the image, installing packages with uv (there is no `pip`), headless plots, and what to do when the policy blocks a request.

- **Change network rules live** with `openshell policy set deep-agents-demo --policy policy.yaml --wait`. Filesystem, Landlock and process settings are fixed at creation: recreate the sandbox to change them.
- **Watch denials** with `openshell logs deep-agents-demo --since 5m --source sandbox`.
- **Clean up** with `openshell sandbox delete deep-agents-demo`.

> [!NOTE]
> Rules bind to real binary paths, not symlinks. If you change the image or install another Python or uv, update the paths in `policy.yaml`.

### Start over

`uv run deep-agents-demo --clear-sandbox` empties `/sandbox` (every user's and chat's folder: code, outputs, virtual environments, uv's cache) and the agent's files in `/tmp`. It asks first; `--yes` skips the question. The sandbox, image and policy are kept, so it is much faster than recreating. Conversation history is kept; use `--thread <new>` for a fresh conversation too.

### Upgrading an existing sandbox

Before chat folders, every chat worked in `/sandbox` itself. Those files, and the old shared `.venv` and `.cache`, are not visible to chats any more. Move them with your user name (the demo can't guess whose they are):

```bash
uv run deep-agents-demo --user alice --tidy-sandbox --dry-run   # print the plan
uv run deep-agents-demo --user alice --tidy-sandbox             # do it
```

| Entry in `/sandbox` | What tidy does |
| --- | --- |
| Visible loose files and folders | moves them into `/sandbox/alice/old-files/`, which becomes a chat you can `/switch` to |
| Hidden entries (`.config`, `.profile`...) | keeps them where they are |
| Users' chat folders | keeps them |
| `.venv` and `.cache` | deletes them; they are rebuilt on demand |

The dry run also lists what it keeps.

## OpenShell on Windows

OpenShell lists Windows (WSL 2 + Docker Desktop) as experimental. This setup works, with the demo itself running on Windows:

1. **Install Ubuntu** in WSL 2: `wsl --install -d Ubuntu-24.04`.
2. **Install Docker Desktop.** In Settings, turn on **Resources → WSL integration → Ubuntu-24.04** and **Resources → Network → Enable host networking**. OpenShell's supervisor container uses host networking to reach the gateway on `127.0.0.1`; without this setting, "host" is Docker Desktop's VM and sandboxes fail with "Startup configuration fetch failed".
3. **Restart Ubuntu** with `wsl --terminate Ubuntu-24.04`, so its services pick up the `docker` group that Docker Desktop added. Otherwise the gateway fails with "no compute driver configured".
4. **Inside Ubuntu,** run steps 1 to 3 above. The repo can stay on Windows: `cd /mnt/c/...` to it before building the image.
5. **On Windows,** let the demo read the gateway config from Ubuntu by adding this to `.env` (with your Ubuntu user name):

   ```dotenv
   XDG_CONFIG_HOME=\\wsl.localhost\Ubuntu-24.04\home\<user>\.config
   ```

   Leave the value unquoted: quoting it makes `.env` parsing drop one of the two leading backslashes.

After a reboot, the gateway can start before Docker Desktop is ready. If `openshell status` fails, run `systemctl --user restart openshell-gateway` in Ubuntu.

## Daytona (remote)

```dotenv
SANDBOX_PROVIDER=daytona
SANDBOX_ISOLATION=none
DAYTONA_API_KEY=your-key
```

The demo uses `DAYTONA_SANDBOX_ID` if set, otherwise the ID saved in `data/daytona_sandbox_id.txt`, otherwise it creates a sandbox and saves its ID. The sandbox image needs Git, uv or whatever the task requires; private Git access and network rules are configured in Daytona.

> [!WARNING]
> Daytona sandboxes are kept after the program exits. Stop and delete them in Daytona to avoid charges, and export anything you need first.

## Try it

- `Create hello.py in the working directory and execute it.`
- `Clone <repo URL>, inspect it and run the tests.`
- `Retrieve the requirements with search_docs and implement them in the repository.`

Documents stay local: `search_docs` queries the index on your machine and nothing in `docs/` is uploaded.
