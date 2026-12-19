import unittest
from fractions import Fraction

from coseltune import select
from reproduce.coverage import analytic, cohort


class SelectionTests(unittest.TestCase):
    def test_full_suffix_and_redraw(self):
        labels = [-100] * 95 + [1] * 5
        a = select(labels, 93, example_id="paper")
        b = select(labels, 93, example_id="paper", epoch=1)
        self.assertEqual(a.suffix, tuple(range(93, 100)))
        self.assertEqual(a.targets, tuple(range(94, 99)))
        self.assertEqual(len(a.prefix), 3)
        self.assertNotEqual(a.prefix, b.prefix)
        self.assertEqual(a, select(labels, 93, example_id="paper"))

    def test_overflowing_question(self):
        # The last prompt state and the state before EOS are both supervised.
        labels = [-100] * 74 + [4, 12, 65, 74, 18, 2]
        m = select(labels, 56, example_id="example")
        self.assertEqual(len(m.positions), 8)
        self.assertFalse(m.prefix)
        self.assertEqual(m.targets, tuple(range(73, 79)))
        self.assertTrue(set(m.targets) <= set(m.suffix))

    def test_proposition_one_for_consecutive_passes(self):
        for a in range(4, 33):
            for k in range(3, a):
                labels = [-100] * 40 + [1] * a
                seen = set()
                for t in range(1, 6):
                    mask = select(labels, 39, example_id="rotation", epoch=3 + t,
                                  budget=Fraction(k, len(labels)))
                    self.assertEqual(len(set(mask.positions)), k)
                    self.assertEqual(mask.targets, mask.positions)
                    self.assertEqual((mask.targets[0], mask.targets[-1]), (39, 38 + a))
                    seen.update(mask.targets)
                    self.assertEqual(len(seen), min(a, 2 + t * (k - 2)))

    def test_fixed_and_rotating_share_first_pass(self):
        labels = [-100] * 60 + [1] * 20
        first = select(labels, 59, example_id="demo")
        self.assertEqual(first, select(labels, 59, example_id="demo", schedule="fixed", epoch=8))
        self.assertNotEqual(first, select(labels, 59, example_id="demo", epoch=1))

    def test_invalid_inputs(self):
        for labels, d in [([-100] * 90, 30), ([7] * 100, 45), ([-100] * 10 + [2] * 10, 9)]:
            with self.assertRaises(ValueError):
                select(labels, d, example_id="x")

    def test_paper_totals(self):
        counts, horizon, expected = analytic(cohort(), 10)
        self.assertEqual(counts, [2148457, 4292818, 5113604, 5113618])
        self.assertEqual(horizon, {3: 2043, 4: 5})
        self.assertAlmostEqual(100 * expected / counts[-1], 88.21, places=2)


if __name__ == "__main__":
    unittest.main()
