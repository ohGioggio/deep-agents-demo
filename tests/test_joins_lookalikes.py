"""J5: more look-alikes are spelled out in approvals and file names (A7's ruling, extended)."""
import io
import unittest
from pathlib import Path

from deep_agents_demo.models.approvals import ApprovalRequest
from deep_agents_demo.persistence.outputs import OutputFile
from deep_agents_demo.ui.cli.prompts import CliInteraction
from deep_agents_demo.ui.cli.render import format_files
from deep_agents_demo.ui.cli.richui.interaction import RichInteraction
from deep_agents_demo.ui.cli.richui.theme import make_console
from deep_agents_demo.ui.cli.visible import masked, visible

NEW = [chr(c) for c in (0x115F, 0x1160, 0x3164, 0xFFA0, 0x17B4, 0x17B5, 0x2800, 0x034F, 0x2065,
                        *range(0xFFF0, 0xFFF9), 0xE0080, 0xE00FF, 0xE01F0, 0xE0FFF,
                        *range(0x1BCA0, 0x1BCA4), *range(0x1D173, 0x1D17B))]
SPACES = [chr(c) for c in (0xA0, 0x1680, *range(0x2000, 0x200B), 0x202F, 0x205F)]
ZWJ, ZWNJ, VS, IVS = "\u200d", "\u200c", "\ufe0f", "\U000e0100"
SCOTLAND = "\U0001F3F4" + "".join(chr(0xE0000 + ord(c)) for c in "gbsct") + "\U000E007F"
# What people write: none of it may change, in a file name or in an approval.
KEPT = (
    "می" + ZWNJ + "روم",                                   # Persian
    "क्" + ZWJ + "ष",                                       # Hindi
    "👨" + ZWJ + "👩" + ZWJ + "👧",                         # a family
    "\U0001F3F3" + VS + ZWJ + "\U0001F308",                # rainbow flag
    "\U0001F441" + VS + ZWJ + "\U0001F5E8" + VS,           # eye in speech bubble
    "1" + VS + "\u20e3", "#" + VS + "\u20e3", "*" + VS + "\u20e3",  # keycaps
    "\u2764" + VS + ZWJ + "\U0001F525",                     # heart on fire
    SCOTLAND, "✔" + VS, "葛" + IVS, "公園の地図　二", "città Ångström", "עברית العربية",
)


def escape(char):
    code = ord(char)
    return f"\\x{code:02x}" if code < 256 else f"\\u{code:04x}" if code < 0x10000 else f"\\U{code:08x}"


def spelled(text, hidden):
    return "".join(escape(c) if c in hidden else c for c in text)


def strict(text):
    return visible(text, strict=True)


def plain_approval(text):
    said = []
    CliInteraction(ask=lambda _p: "a", say=said.append).decide(
        ApprovalRequest(title="t", summary=text, diff="", full=""))
    return "\n".join(said)


def rich_approval(text):
    out = io.StringIO()
    console = make_console(file=out, width=400, force_terminal=False)
    RichInteraction(console, ask=lambda _p: "a").decide(
        ApprovalRequest(title="t", summary=text, diff="", full=""))
    return out.getvalue()


def listing(name):
    return format_files([OutputFile(name, 1, 1, "md", "", "2026-12-24T10:00:00+00:00", Path("x"))], "folder")


class Check(unittest.TestCase):
    longMessage = False

    def table(self, rows):
        """(input, expected) rows, every wrong one in one message."""
        wrong = [f"{text!a} -> {strict(text)!a}, not {expected!a}"
                 for text, expected in rows if strict(text) != expected]
        self.assertTrue(not wrong, "\n".join(wrong[:12]))


class ListTests(Check):
    def test_the_added_characters(self):
        self.table((f"a{c}b", f"a{escape(c)}b") for c in NEW)
        self.table((f"公{c}園", f"公{escape(c)}園") for c in NEW)

    def test_a_joiner_that_can_only_hide(self):
        rows = []
        for j in (ZWJ, ZWNJ):
            rows += [(f"bu{j}ild", f"bu{escape(j)}ild"),
                     (f"build{j}", f"build{escape(j)}"),
                     (f"{j}build", f"{escape(j)}build"),
                     (j, escape(j)),
                     (f"bu{j * 40}ild", f"bu{escape(j) * 40}ild"),
                     (f"ب{j * 3}ر", f"ب{escape(j) * 3}ر"),             # no text needs three
                     (f"a{j}\u200bb", f"a{escape(j)}\\u200bb"),        # beside one that is spelled out
                     (f"ب{j}x", f"ب{j}x"), (f"x{j}ر", f"x{j}ر")]     # one side only is ASCII
        self.table(rows)

    def test_joiners_and_selectors_mixed_are_one_run(self):
        hidden = (ZWJ, VS)
        for unit in (ZWJ + VS, VS + ZWJ, ZWNJ + IVS):
            text = "bu" + unit * 20 + "ild"
            self.table([(text, spelled(text, unit))])
        self.table([("a" + ZWJ + VS + ZWJ, "a" + spelled(ZWJ + VS + ZWJ, hidden))])

    def test_a_selector_after_ascii_or_after_a_selector(self):
        rows = []
        for s in (VS, "\ufe00", "\u180b", "\u180f", IVS, "\U000e01ef"):
            rows += [(f"a{s}b", f"a{escape(s)}b"), (f"build{s}", f"build{escape(s)}"), (s, escape(s)),
                     (f"葛{s}{s}", f"葛{s}{escape(s)}")]
        rows += [("build" + VS * 40, "build" + escape(VS) * 40),
                 ("1" + VS, "1" + escape(VS)),                              # not a whole keycap
                 ("a" + VS + "\u20e3", "a" + escape(VS) + "\u20e3"),
                 ("1" + IVS + "\u20e3", "1" + escape(IVS) + "\u20e3"),
                 ("1" + VS + VS + "\u20e3", "1" + escape(VS) * 2 + "\u20e3")]
        self.table(rows)

    def test_three_or_more_in_a_row_are_spelled_out_whatever_surrounds_them(self):
        rows = [("é" + (ZWJ + VS) * 20 + "ild", "é" + spelled((ZWJ + VS) * 20, (ZWJ, VS)) + "ild")]
        for run in (ZWJ + VS + ZWJ, VS + ZWJ + VS, ZWNJ * 3, ZWJ + IVS + ZWNJ + VS):
            rows.append((f"ب{run}ر", f"ب{spelled(run, run)}ر"))
            rows.append((f"👨{run}👩", f"👨{spelled(run, run)}👩"))
        self.table(rows)

    def test_a_flag_code_longer_than_six_letters_is_not_kept(self):
        tags = "".join(chr(0xE0000 + ord(c)) for c in "deleteall")  # no space: only the length stops it
        self.table([("\U0001F3F4" + tags + "\U000E007F",
                     "\U0001F3F4" + spelled(tags + "\U000E007F", tags + "\U000E007F"))])

    def test_ordinary_text_is_unchanged_everywhere(self):
        self.table((text, text) for text in KEPT)
        for name, render in (("plain", plain_approval), ("rich", rich_approval), ("listing", listing)):
            out = render(" ".join(KEPT) if name != "listing" else "".join(KEPT))
            changed = [text for text in KEPT if text not in out]
            self.assertTrue(not changed, f"{name}: {changed!a}")

    def test_prose_is_untouched_and_the_mask_keeps_the_length(self):
        text = "a" + ZWJ + "b" + VS + "".join(NEW) + "".join(SPACES)
        self.assertEqual(visible(text), text)
        hidden = masked(text, strict=True)
        self.assertEqual(len(hidden), len(text))
        self.assertEqual(hidden, "a\ufffdb\ufffd" + "\ufffd" * len(NEW) + "".join(SPACES))


class SpaceTests(unittest.TestCase):
    longMessage = False

    def test_spaces_are_spelled_out_in_approvals_only(self):
        text = "".join(f"a{c}b " for c in SPACES)
        for name, render in (("plain", plain_approval), ("rich", rich_approval)):
            out = render(text)
            wrong = [f"{c!a}" for c in SPACES if f"a{escape(c)}b" not in out]
            self.assertTrue(not wrong, f"{name} approval keeps {wrong}")
        for c in SPACES:
            self.assertTrue(f"a{c}b" in listing(f"a{c}b"), f"the listing changed {c!a}")
            self.assertEqual(strict(f"a{c}b"), f"a{c}b", ascii(c))
        self.assertTrue("a b\u3000c" in plain_approval("a b\u3000c"), "U+0020 and U+3000 stay")

    def test_a_joiner_beside_such_a_space_is_spelled_out_too(self):
        out = plain_approval("a\xa0" + ZWJ + "\xa0b")
        self.assertTrue("a\\xa0\\u200d\\xa0b" in out, ascii(out))


if __name__ == "__main__":
    unittest.main()
