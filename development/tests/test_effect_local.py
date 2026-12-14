import unittest

from eval.scripts.effect_local import Local, Tape, rate


class TestField(unittest.TestCase):
    def test_only_the_local_choice_can_affect_use_not_replay(self):
        for kind in ("use", "gap", "yoked", "warm"):
            rates = [rate(kind, True, u, True, False) for u in (False, True)]
            self.assertEqual(rates[0] != rates[1], kind in ("use", "warm"))
        self.assertEqual(rate("cost", False, True, False, True), 0.30)

    def test_unrelated_choice_cannot_write_into_donor(self):
        a, b = Tape(0, start=2810000), Tape(0, start=2810000)
        self.assertEqual(a.donor, b.donor)
        self.assertEqual(set(a.donor), {True, False})

    def test_triggered_and_myopic_planners_receive_identical_draws(self):
        actors = [Local(7, p) for p in ("carry", "now", "next")]
        for j in range(12):
            for a in actors:
                a.choose(3 * j)
                a.observe(j % 2, int(j % 3 == 0))
                a.time.events += 1
            self.assertEqual(len({a.model.view for a in actors}), 1)
            self.assertEqual(len({a.rng.getstate() for a in actors}), 1)
