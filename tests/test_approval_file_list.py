"""The approval summary's list of files is capped as a whole: many long names can't fill the screen."""
import unittest

from deep_agents_demo.features.skills.manager import SkillChange


class FileList(unittest.TestCase):
    def request(self, names):
        return SkillChange("create", "demo", "alice", after={name: "x\n" for name in names},
                           version_to=1).as_request()

    def listing(self, request):
        line = next(line for line in request.summary.split("\n") if line.startswith("  Changes:"))
        return line.split("files: ", 1)[1]

    def test_many_long_names_are_capped_and_the_rest_is_in_the_full_text(self):
        names = [f"f{i:02}" + "w" * 497 for i in range(30)]
        request = self.request(names)
        self.assertEqual(self.listing(request), f"{names[0]} and 29 more; see the full text")
        self.assertLess(sum(1 + len(line) // 80 for line in request.summary.split("\n")), 25)
        cut = request.full.split("--- files after the change ---")[0]
        for name in names[1:]:
            self.assertIn(f"=== file ===\n{name}\n", cut)
        self.assertNotIn(f"=== file ===\n{names[0]}\n", cut)

    def test_the_list_may_be_exactly_a_thousand_characters(self):
        names = ["a" * 499, "b" * 499]  # with ", " between them: 1000
        self.assertEqual(self.listing(self.request(names)), ", ".join(names))
        longer = ["a" * 499, "b" * 500]
        request = self.request(longer)
        self.assertEqual(self.listing(request), f"{longer[0]} and 1 more; see the full text")
        self.assertIn(f"=== file ===\n{longer[1]}\n", request.full)

    def test_the_count_covers_names_past_both_caps(self):
        names = [f"n{i:02}" + "w" * 97 for i in range(45)]  # 100 characters each: nine fit
        request = self.request(names)
        self.assertEqual(self.listing(request), ", ".join(names[:9]) + " and 36 more; see the full text")
        cut = request.full.split("--- files after the change ---")[0]
        self.assertEqual(cut.count("=== file ===\n"), 36)

    def test_the_first_name_is_always_shown(self):
        names = ["a" * 5000, "b.md"]
        listing = self.listing(self.request(names))
        self.assertTrue(listing.startswith("a" * 500 + "… [4500 more characters"), listing[-100:])

    def test_ordinary_lists_are_as_before(self):
        self.assertEqual(self.listing(self.request(["SKILL.md", "template.md"])), "SKILL.md, template.md")
        names = [f"f{i:02}.md" for i in range(46)]
        self.assertEqual(self.listing(self.request(names)),
                         ", ".join(names[:30]) + " and 16 more; see the full text")


if __name__ == "__main__":
    unittest.main()
