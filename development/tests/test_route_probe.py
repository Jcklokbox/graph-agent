"""Audit what is seen while a route is unavailable, independent of the tested policy."""

import pickle
import unittest
from collections import Counter

from eval.scripts.route_probe import (
    BLOCKS,
    BRANCHES,
    CODES,
    FORKS,
    TASTES,
    TRIPS,
    CommonExperience,
    Scene,
    acquire,
    expose,
)


class Recorder:
    def __init__(self):
        self.seen, self.feedback = [], []

    def step(self, x):
        assert len(self.seen) == len(self.feedback)
        assert not self.feedback or self.feedback[-1] == x
        self.seen.append(x)
        return len(self.seen) // 2 % 2

    def learn(self, y):
        assert len(self.seen) == len(self.feedback) + 1
        self.feedback.append(y)


class RevaluationProtocol(unittest.TestCase):
    def test_equal_coverage_opposite_targets_and_balanced_wiring(self):
        layouts = Counter()
        for i in range(BLOCKS):
            scene = Scene(i, "woven")
            layouts[scene.wiring, scene.order[0]] += 1
            self.assertEqual(Counter(scene.forks), Counter({row: 8 for row in FORKS}))
            self.assertEqual(Counter(scene.tastes), Counter({row: 8 for row in FORKS}))
            for row in FORKS:
                self.assertNotEqual(scene.correct(row, 0), scene.correct(row, 1))
                self.assertEqual(scene.correct(row, None), "?")
        self.assertEqual(set(layouts.values()), {BLOCKS // 10})
        self.assertEqual(len(layouts), 10)

    def test_joint_food_code_has_no_univariate_evidence_by_construction(self):
        scene = Scene(8, "woven")
        by_food = [[scene.food(*row, 0)[:-1] for row in FORKS if row[0] == z] for z in (0, 1)]
        self.assertTrue(set(by_food[0]).isdisjoint(by_food[1]))
        self.assertEqual(list(map(sum, zip(*by_food[0]))), list(map(sum, zip(*by_food[1]))))

    def test_only_direct_food_experience_between_training_and_probe(self):
        for code in CODES:
            scene = Scene(3, code)
            trained, _ = acquire(scene, Recorder())
            acquired, first_food = pickle.loads(trained)
            self.assertEqual(len(acquired.seen), 2 * TRIPS)
            self.assertEqual(acquired.feedback[-1], first_food)
            for i, x in enumerate(acquired.seen):
                fork, q, _identity = scene.decode(x)
                self.assertEqual(fork, int(i % 2 == 0))
                if fork:
                    move = (i + 1) // 2 % 2
                    routed = scene.decode(acquired.feedback[i])[2]
                    self.assertEqual(routed, move ^ q ^ scene.wiring)
                    self.assertEqual(acquired.feedback[i][-1], 0)
                else:
                    self.assertEqual(acquired.feedback[i][-1], int(scene.training[i // 2]))
            tapes = [pickle.loads(expose(scene, trained, b)) for b in BRANCHES]
            for tape in tapes:
                self.assertEqual(tape.seen[: 2 * TRIPS], acquired.seen)
                self.assertEqual(len(tape.seen), 2 * TRIPS + TASTES)
                self.assertEqual(len(tape.feedback), len(tape.seen) - 1)
                self.assertFalse(any(scene.decode(x)[0] for x in tape.seen[-TASTES:]))
            self.assertEqual(len({tuple(x[:-1] for x in tape.seen) for tape in tapes}), 1)
            self.assertGreaterEqual(scene.draws[-1], 0.9)

    def test_equal_coverage_does_not_override_the_probe(self):
        scene = Scene(5, "plain")
        trained, visits = acquire(scene, CommonExperience(scene))
        self.assertEqual(visits, TRIPS // 4)
        pair = pickle.loads(expose(scene, trained, 1))
        x = scene.fork(FORKS[0], 0)
        pair.learn(x)
        self.assertEqual(len(pair.history), TASTES + 2 * TRIPS)
        self.assertEqual([e.action for e in pair.history], pair.actions)
        self.assertTrue(all(a.destination == b.origin for a, b in zip(pair.history, pair.history[1:])))
        pair.compare(x)
        self.assertIsNone(pair.current.rng.force)
        self.assertEqual(pair.current.rng.nominal, pair.current.last_decision.action)
