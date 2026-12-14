import unittest

from eval.scripts.quiet_cost import START, adjusted, make
from eval.scripts.quiet_probe import Result, scene_for


class PriceTests(unittest.TestCase):
    def test_only_informative_purchases_can_add_a_bonus(self):
        for world, delta in (("absent", -0.2), ("appear", 0.3)):
            r = Result(0, "test", world, 0, 1, 0, 1, 1, 1, 1, 1, 0)
            self.assertAlmostEqual(adjusted(r), 1.2 + delta / 640)

    def test_new_seeds_not_a_rerun_of_the_first_panel(self):
        old = {scene_for(i).seed for i in range(48)}
        new = {scene_for(i, START).seed for i in range(48)}
        self.assertEqual(len(old | new), 96)

    def test_myopic_control_does_not_infer_a_future_benefit(self):
        a = make(1, 8, "myopic")
        for t in range(50):
            a._record((0,), 0, t % 2, (1,))
            a._record((1,), t % 2, 1, (0,))
            a._record((0,), 1, int(t % 5 > 1), (1,))
        offer = a.offer((0,))
        self.assertEqual(offer.ties, (1,))
        self.assertEqual([o.information for o in offer.options], [0, 0])
