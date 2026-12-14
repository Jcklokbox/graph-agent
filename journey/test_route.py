"""Contract and negative checks. All work on practice schedules or hand examples."""

import unittest
from dataclasses import replace
from functools import partial
from statistics import fmean

from journey.controller import RouteAgent, split, suffix
from journey.rivals import FACTORY
from journey.roads import PRACTICE, District
from journey.score import estimate


class Constant:
    def __init__(self, d, n, index, seed, *, a):
        self.a = a

    def step(self, x):
        return self.a

    def learn(self, y):
        pass


class RoadTests(unittest.TestCase):
    def test_timing_and_prefix(self):
        game = District("practice", replace(PRACTICE["bare"], horizon=60), 17, "passage")
        game.cut = 11
        game.draws = tuple(((0.5,),) for _ in game.draws)
        target = game.routing[4].index(1)
        trace, row = game.pair(partial(Constant, a=target))
        # Started at 9, paid at 11: not eligible. At 12 it is.
        self.assertEqual(row["delay"], 3)
        self.assertEqual(row["covered"], 100)
        self.assertEqual(row["learned"], 0)
        self.assertEqual(row["stable"], 0)
        self.assertAlmostEqual(row["changed"], 100 * 16 / 60)
        self.assertEqual(trace[180:194], "0" * 14)
        self.assertEqual(trace[194], "1")
        self.assertEqual(game.pair(trace=trace), (trace, row))
        old = game.routing[4].index(0)
        _, steady = game.pair(partial(Constant, a=old))
        self.assertEqual(steady["delay"], 49)
        self.assertEqual(steady["covered"], 0)
        self.assertEqual(steady["changed"], steady["stable"])

    def test_changed_choices_are_not_available_in_advance(self):
        game = District("practice", PRACTICE["bare"], 1, "passage")
        h = game.spec.horizon
        tape, _ = game.pair(RouteAgent)
        # Even on a neutral free choice where either command would have
        # earned exactly the same, a premature divergence is an error.
        edit = 2 * h + 1
        bad = tape[:edit] + str(1 - int(tape[edit])) + tape[edit + 1 :]
        with self.assertRaisesRegex(ValueError, "before a difference"):
            game.pair(trace=bad)
        wrong = tape[:h] + str(1 - int(tape[h])) + tape[h + 1 :]
        with self.assertRaisesRegex(ValueError, "Invalid payment"):
            game.pair(trace=wrong)
        with self.assertRaises(ValueError):
            game.pair(trace=tape[:-1])

    def test_fee_intervention(self):
        args = ("practice", PRACTICE["lane"], 2, "toll")
        paid = District(*args)
        free = District(*args, free=True)
        self.assertGreater(paid.charge, 0)
        self.assertEqual(free.charge, 0)
        self.assertEqual(
            {k: v for k, v in vars(paid).items() if k != "charge"},
            {k: v for k, v in vars(free).items() if k != "charge"},
        )
        self.assertEqual(paid.routing[4], paid.routing[5])
        new = partial(Constant, a=paid.routing[4].index(1))
        old = partial(Constant, a=paid.routing[4].index(0))
        self.assertEqual(paid.pair(new), free.pair(new))
        self.assertGreater(paid.pair(old)[1]["expected"], free.pair(old)[1]["expected"])

    def test_opaque_code_permutation(self):
        terrain = PRACTICE["lane"]
        a = District("practice", terrain, 0, "ferry")
        b = District("practice", terrain, 0, "ferry")
        b.frames = tuple((not k, not i, j) for i, j, k in b.frames)
        b.position = (a.position + 1) % 4
        self.assertEqual(a.pair(RouteAgent), b.pair(RouteAgent))

    def test_true_return_and_single_observation(self):
        row = [(0, 1, 0), (0, 0, 0), (1, 0, 1)]
        self.assertEqual(suffix(row, 0), row[1:])
        self.assertIsNone(suffix(row, 2))
        self.assertGreater(split([9, 1], [10, 10]), 0)
        self.assertLess(split([5, 5], [10, 10]), 0)
        actor = RouteAgent(3, 2, 0)
        with self.assertRaises(RuntimeError):
            actor.learn((0, 0, 1))
        with self.assertRaises(ValueError):
            actor.step((0, 0, 2))
        a = actor.step((0.5, 0, 1))
        prior = actor.last_decision
        with self.assertRaises(RuntimeError):
            actor.step((0.5, 0, 1))
        actor.learn((1, 0, 1))
        with self.assertRaises(ValueError):
            actor.step((1, 0, 0))
        actor.step((1, 0, 1))
        self.assertEqual(actor.origin[(0, 1)].all[(0, 1)], 1)
        self.assertEqual(actor.direct[(0, 1)].trials[a], 1)
        self.assertIn(f"Choice {a},", prior.explain())
        self.assertAlmostEqual(max(prior.scores), prior.scores[a])

    def test_rival_receipts(self):
        game = District("practice", replace(PRACTICE["lane"], horizon=112), 4, "ferry")
        for key, actor in FACTORY.items():
            with self.subTest(key=key):
                tape, row = game.pair(actor)
                self.assertEqual(game.pair(trace=tape), (tape, row))

    def test_stratified_unit(self):
        rows = {"a": (1, 3), "b": (4, 4), "c": (2, 2)}
        row = estimate(rows)
        self.assertAlmostEqual(row["mean"], fmean([2, 4, 2]))
        self.assertAlmostEqual(row["se"], 1 / 3)
        self.assertAlmostEqual(row["floor3"], row["mean"] - 1)


if __name__ == "__main__":
    unittest.main()
