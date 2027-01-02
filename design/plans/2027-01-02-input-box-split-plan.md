# Input box: split and faster file menu

**Goal:** `/attach` and `/image` stop lagging in large folders, and `InputBox.read` (about 180 lines of
nested functions) becomes small parts that can be tested without a terminal. Nothing else the user sees changes.

**Measured (2027-01-02, Windows, keys sent one at a time):** every key press rebuilds the menu 4-5 times, and for
`/attach` each rebuild reads the folder: about 20 ms per key with 50 files, 90-210 ms with 500, 740-1,010 ms with 2,000.

## Rules
- No new dependency. Same keys, same look, same messages; `tests/test_slash_menu.py` passes unchanged.
- The menu module and the new state module import no agent code: the box must still open at once.
- A file name is still shown masked (`shown_name`, `_Masked`), and `/attach` still lists files only.

## Task 1: read the folder once per key
Files: `ui/cli/richui/input_box.py`, `ui/cli/richui/menu.py`, `tests/test_slash_menu.py`.
- Failing test: type `/attach f` in a folder with files and count the folder reads; at most one per text typed.
- `menu()` keeps its last answer for the same text. Typing, Backspace or a recalled line gives a new text, so a
  file added meanwhile shows at the next key.
- `_file_items` uses `os.scandir` and looks at the ending before asking whether it is a file. A link to a file still counts.
- Measure again with the same script and put the numbers in the commit message.

## Task 2: the state, without a terminal
Files: new `ui/cli/richui/box_state.py`, new `tests/test_box_state.py`.
- `BoxState(commands, chats_provider, agents_provider, cwd)`: what one `read` knows. Holds the selected row, dismissed
  and history flags, and the providers' answers.
- `menu(text) -> Menu | None`, `selected(text) -> tuple[Menu, MenuItem] | None`, `ghost(text, at_end) -> str`,
  `move(text, step)`, `dismiss()`, `changed()`, and `filled(text, space) -> str` (the line with the chosen item put in).
- Tests: every command that needs an argument, `/room` after ` -- `, `/rename` without a list, the row staying in range
  when the list gets shorter, Esc then typing opens the menu again, a recalled line starts closed.

## Task 3: the box only draws and listens
File: `ui/cli/richui/input_box.py`.
- `read` builds the buffer and runs the application; `_keys(state, buffer)` and `_layout(state, buffer, label)` hold
  the rest. Tab and Right share one function (the same code is written twice today).
- No function over 60 lines.

## Checks
- `test_slash_menu.py`, `test_box_state.py`, types and lint per task; the full suite once at the end.
- By hand, in a real terminal: `/`, `/attach` in a big folder, `/switch`, Up and Down, Esc, Ctrl+C, Ctrl+D, a resize.

## Not in this plan
The microphone key (dictation, v0.12.0). It would be added in `_keys`, so doing this first makes it simpler.
