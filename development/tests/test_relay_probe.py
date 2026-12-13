"""Audit the changed-link probe without using the candidate solver."""

import itertools
import unittest
from collections import Counter

from eval.scripts.relay_probe import BLOCKS, CHANGES, FORKS, N, Scene


class RelayProtocol(unittest.TestCase):
    def test_intermediate_change_is_not_present_in_actions_or_rewards(self):
        for i in (0, 7, 18, 30):
            scene = Scene(i)
            for bad in (0, 1):
                original = scene.tape(None, bad)
                self.assertEqual(len(original), 6 * N)
                for changed in (0, 1):
                    other = scene.tape(changed, bad)
                    self.assertTrue(all(a.destination == b.origin for a, b in itertools.pairwise(other)))
                    self.assertEqual(original[: 3 * N], other[: 3 * N])
                    self.assertEqual(original[-N:], other[-N:])
                    self.assertEqual(
                        [(e.action, e.reward) for e in original], [(e.action, e.reward) for e in other]
                    )
                    n = 0
                    for a, b in zip(original, other):
                        if a.destination != b.destination:
                            n += 1
                            self.assertEqual(scene.decode(a.origin)[1], 1)
                            self.assertEqual(scene.decode(a.origin)[3], changed)
                            self.assertEqual(scene.decode(a.destination)[:6], scene.decode(b.destination)[:6])
                    self.assertEqual(n, N // 2)

    def test_every_fork_action_tried_equally_and_never_retried_after_change(self):
        scene = Scene(25)
        tape = scene.tape(0, 0)
        visits = Counter()
        for i, e in enumerate(tape):
            fork, waypoint, food, room, cue, _marker, _taste = scene.decode(e.origin)
            self.assertEqual(fork + waypoint + food, 1)
            if fork:
                self.assertLess(i, 3 * N)
                visits[room, cue, e.action] += 1
            if waypoint:
                self.assertLess(i, 5 * N)
            if not food:
                self.assertEqual(e.reward, 0)
        self.assertEqual(Counter(visits.values()), {N // 8: 8})
        self.assertEqual(tape[-1].reward, 0)
        self.assertEqual(tape[-1].destination, scene.observe(0, *FORKS[0]))

    def test_counterbalanced_wiring_and_local_not_global_flip(self):
        layouts = Counter()
        for i in range(BLOCKS):
            scene = Scene(i)
            layouts[scene.entry, scene.exit] += 1
            for change in CHANGES:
                a = scene.required(change, 0)
                b = scene.required(change, 1)
                old = scene.required(None, 0)
                for row, left, right, prior in zip(FORKS, a, b, old):
                    self.assertNotEqual(left, right)
                    self.assertEqual(left != prior, change == row[0])
        self.assertEqual(len(layouts), 16)
        self.assertEqual(set(layouts.values()), {2})
