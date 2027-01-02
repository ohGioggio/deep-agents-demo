# The terminal UI

How to use the chat in a terminal: what is on screen, the `/` menu, stopping a reply and plain output.

```bash
uv run deep-agents-demo
```

Type a message and press `Enter`. Type `/` for the commands, and `exit` to quit.

## What you see

<p align="center"><img src="../assets/chat-preview.svg" width="100%" alt="The chat in a terminal: a timeline of tool calls with a researcher subagent and two plan steps nested under it, a [file] link, the answer in a framed box with its footer (time, tokens, duration), and the / command menu above the input box with /switch selected"/></p>

- **The input box** (`parks › …`, the chat's name) stays at the bottom. What you
  send stays on screen as `parks › your message`.
- **A fast start.** The box (or the plain `[chat] You:` prompt) appears in under
  a second, and the agent loads in the background while you type. A first line
  sent before it is ready waits and shows `Loading… N s`; `Ctrl+C` there quits.
  Until then `/switch`, `/delete` and `/room` complete nothing. If the load
  fails, the chat says `Couldn't start: …` and that your line was not sent.
- **The timeline** shows each turn as it happens: one line per tool call (name,
  short arguments, ✓ / ✗ with a short result, duration), with subagents, plan
  steps and their calls nested under it. Subagents and plan steps end with their
  short answer and their own footer; text the agent writes beside a tool call is
  one grey line. What is running shows a spinner with the elapsed time, and
  `thinking… N s` shows while the model is silent. Plan and room messages (a
  failed review and why, "Stopped.", a used-up budget) are grey lines.
- **Answers** stream into a box as Markdown: the main answer, and each turn of a
  room. The box's bottom edge is its footer: end time · tokens in / out (the whole
  turn, subagents and plan steps included) · duration. While a long answer
  streams, the newest lines stay in view.
- **Approvals** show a panel with the change and the `[a]pprove [r]eject [d]iff
  [f]ull file` keys; `d` shows a coloured diff. The live view pauses while you
  answer.
- **`[file]` lines** link to the [delivered file](files.md) (click them in Windows
  Terminal). `/threads`, `/files` and `/agents` print tables. `--verbose` adds
  each tool call's full arguments and result under its line.

Colours: tool calls cyan, subagents pink, plan steps and rooms blue, files and
success green, approvals amber, failures red, timings grey.

## The `/` command menu

Type `/` in the input box: a framed menu of up to 5 commands opens above the box
and narrows as you type.

| Key | Does |
| --- | --- |
| type after `/` | filter (contains); an exact match comes first, then names starting with what you typed |
| `Up` / `Down` | move the selection and scroll past 5 (the first match is selected); with the menu closed, recall earlier messages |
| `Tab` or `Right` | accept the selection, whose rest is shown in grey in the box |
| `Enter` | run the selection; a command that needs an argument (`/switch`, `/delete`, `/rename`, `/room`, `/image`, `/attach`) is filled in and waits for it |
| `Esc` | close the menu |

After `/switch ` or `/delete ` the menu lists your chats, after `/room ` your
agents, after `/image ` the PNG and JPG files in the folder you type, and after
`/attach ` the files it accepts there. `/rename` takes a new name, so it shows no
list. The menu and the box resize with the terminal. All commands are listed in
[commands](commands.md).

## Speaking instead of typing

Press `F2`, speak Italian or English, and press `F2` again: your words are in the
input box, for you to check, change and send. It runs on your computer: no sound
is saved or sent, and nothing is sent to the chat until you press `Enter`.

Set it up once:

```bash
uv sync --locked --extra voice
uv run deep-agents-demo --setup-voice
```

`uv sync` removes the extras you don't name: add `--extra attach` if you use it.
`--setup-voice` lists three files (35 MB, from GitHub and Hugging Face), asks, and
checks each one. On Linux, also install PortAudio (`sudo apt install libportaudio2`).

| Key | Does |
| --- | --- |
| `F2` | speak; again: stop, and put the text at the cursor |
| `F3` | change the language, shown in the frame (`EN`, `IT`); `VOICE_LANGUAGE` is the one at start |
| `Esc` | drop the recording |

- **Grey text** above the line shows what is heard so far. It can still change while you
  speak. On a computer that can't keep up, the text comes only at the end.
- `Enter` does nothing until the recording has ended, so half a message is never sent.
- A recording ends by itself after 2 minutes.
- A dictated `/` never starts a command. Approvals are always typed.
- **Set the right language:** with the wrong one, the text is nonsense.
- **Check names and mixed sentences.** In a small test (ten sentences, one person), 1 Italian word of 58
  was wrong, 5 English of 44, and 5 of 37 in Italian with English words such as "pull request".

Dictation uses [TinyASR](https://github.com/dkaraush/tinyasr) and the Silero voice detector
in its model files (TinyASR's code and models are published under Apache 2.0), run by
[Wasmtime](https://wasmtime.dev) without access to your files or the network.

## Stopping a reply

`Ctrl+C` while the agent replies stops that reply and keeps the chat (the screen
shows "Ctrl+C to stop" meanwhile). Send a message to go on. `Ctrl+C` at the
prompt quits, so a quick double press stops the reply and then quits; the chat
is saved.

- The answer being written is discarded: its model call ends at the next token
  and none of it is saved, so the next message continues from the last complete
  one. Nothing new starts after the stop, in the reply or in its subagents, and a
  failed request is not retried. In `--runs` the turn is `interrupted`.
- A tool or a model request already running finishes in the background (a tool's
  result is kept in the chat's history); if that tool itself calls the chat model
  after the stop, that call is cut off. The next message or command waits for it
  and shows `Finishing the stopped reply… N s` (`Ctrl+C` there quits). The wait
  is at most one running tool (a sandbox command up to its timeout) or one model
  request that has not answered yet (up to the request timeout), plus the
  provider's retry delay when a request had just failed: up to 120 s when the
  provider asks for it with `Retry-After`.
- While a [plan, a room or a swarm](agents.md) runs, the first press pauses it and
  the second stops it. At an approval prompt `Ctrl+C` rejects the change. In a
  slash command it stops only that command. With `--prompt` it ends the program.

Known limits: a press during an approval prompt or a plan, room or swarm can
still land inside the screen's drawing; a press just after a reply ends and
before the prompt still ends the app; and a stopped reply's rare notices (a
sandbox reconnecting, an embedding retry) can print over the input box.

**Errors keep the chat open.** A reply or a command that fails prints what went
wrong (`Reply failed: …`, `/switch failed: …`) and you go on. With `--prompt` it
ends the program.

## Hidden characters

Text from the model, tools, files and errors can hold control characters that
move the cursor, erase lines or reorder what you read. They are shown spelled out
(`\x1b`). In approvals and file names, invisible characters such as a zero-width
space are spelled out too. This changes only what you see, never what runs or is
saved.

## Plain output

The Rich UI is used only when you chat (no `--prompt`), stdin and stdout are both
terminals, and `--plain` is not given. Otherwise (`--prompt`, output piped or
redirected, `--plain`) the output is plain text, so scripts keep working. Set
`NO_COLOR=1` to keep the layout without colours. The Rich UI keeps your input
history in `data/history/<user>.txt`.
