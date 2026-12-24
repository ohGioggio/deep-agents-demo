"""J4: in Rich a /room whose follow-up reply fails shows its error once."""
import unittest
from unittest.mock import MagicMock

import test_reply_stop as harness
import test_review_fixes_terminal as fixes


class RoomFollowUpTests(harness.Guarded):
    def test_a_failed_follow_up_is_shown_once(self):
        outcome = {"summary": "agreed", "participants": ["general-purpose"], "rounds": 1, "transcript": [],
                   "format": "round-robin", "note": None}
        runners = MagicMock(return_value={"start_room": lambda _request: outcome})
        for command in ("/room", "/Room"):  # commands are matched whatever the case
            with self.subTest(command=command):
                screen = fixes.OneErrorLineTests.rich_chat(
                    self, [harness.Say(fail=RuntimeError("provider down"))],
                    [f"{command} general-purpose researcher -- q?"], runners_for=runners)
                self.assertEqual(screen.count("provider down"), 1, ascii(screen))


if __name__ == "__main__":
    unittest.main()
