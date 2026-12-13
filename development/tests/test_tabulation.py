"""An alternative evaluation order must preserve counts, time cuts, ties and decisions."""

import unittest
from itertools import product
from random import Random

from eval.scripts.collection_probe import Collector
from eval.scripts.look_probe import Look, Tape, model
from research.distinctions import Attempt, fit


class Tabulation(unittest.TestCase):
    def test_equal_whole_trees_including_time_cuts(self):
        rng = Random(7142)
        for width, k, dated in product((2, 5, 8), (1, 2, 7), (False, True)):
            tape, labels = [], []
            for t in range(75):
                x = tuple(rng.randrange(2) for _ in range(width))
                action = rng.randrange(2)
                answer = int((t < 35) ^ (action == x[0])) % k
                if rng.random() < 0.1:
                    answer = rng.randrange(k)
                tape.append(Attempt(x, action, 0, ()))
                labels.append(answer)
            depth = rng.choice((2, width))
            reference = fit(tape, labels, k, depth=depth, dated=dated)
            scan = fit(tape, labels, k, depth=depth, dated=dated, tabulated=True)
            self.assertEqual(reference, scan)

    def test_equal_actions_on_their_own_histories(self):
        scene = Look(9901)
        scene.training = scene.training[:14]
        scene.samples = scene.samples[:8]
        original, compiled = Tape(scene, False), Tape(scene, False)
        original.learner = Collector(scene.seed, "grouped")
        compiled.learner = Collector(scene.seed, "grouped", tabulated=True)
        for t in (original, compiled):
            t.train(scene, "guide")
        a, b = (t.revalue(scene, 0.6) for t in (original, compiled))
        self.assertEqual(a, b)
        self.assertEqual(model(a), model(b, tabulated=True))

    def test_reference_fallback_and_invalid_codes(self):
        for width in (0, 9):
            sample = [Attempt((0,) * width, 0, 1, ())]
            self.assertEqual(fit(sample, [1], 2), fit(sample, [1], 2, tabulated=True))
        for bad in (Attempt((0, 1), 2, 1, ()), Attempt((0, 2), 1, 1, ())):
            with self.assertRaises(ValueError):
                fit([bad], [1], 2, tabulated=True)
