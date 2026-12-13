"""Information controls on the fresh jointly coded scenes."""

import itertools
import unittest
from collections import Counter, defaultdict

from eval.scripts.crossed_probe import Masked, Scene, scenes


class CodedExposure(unittest.TestCase):
    def test_masking_preserves_the_tape_but_removes_both_single_bit_shortcuts(self):
        for size in (128, 256):
            base = Scene(41, samples=size)
            masked = Masked(base)
            tape, probes, answers = masked.inputs(1, 0)
            original = base.tape(1, 0)
            self.assertEqual(len(tape), 6 * size)
            self.assertEqual(len(set(probes)), 32)
            self.assertEqual(answers[::2], base.required(1, 0))
            self.assertEqual(answers[1::2], answers[::2])
            self.assertEqual(tape[-1].destination, probes[0])
            self.assertTrue(all(a.destination == b.origin for a, b in itertools.pairwise(tape)))
            tables = defaultdict(Counter)
            for i, (new, old) in enumerate(zip(tape, original)):
                self.assertEqual((new.action, new.reward), (old.action, old.reward))
                values = [new.origin[j] ^ f for j, f in zip(masked.order, masked.mask)]
                *roles, m, z, k = values
                self.assertEqual((*roles, m ^ k, z ^ k), base.decode(old.origin))
                _fork, waypoint, food, room, _cue = roles
                if waypoint and i < 3 * size:
                    tables["marker", room, m ^ k][m, k] += 1
                if food:
                    phase = 0 if i < 3 * size else 1 if i < 5 * size else 2
                    tables["taste", phase, z ^ k][z, k] += 1
            for cells in tables.values():
                self.assertEqual(len(cells), 2)
                self.assertEqual(len(set(cells.values())), 1)
                self.assertEqual({a for a, b in cells}, {0, 1})
                self.assertEqual({b for a, b in cells}, {0, 1})

    def test_same_reward_history_when_only_one_room_changes(self):
        for case in ("masked128", "masked256"):
            make = scenes(case, 2)
            x, first, before = make(None, 1)
            y, second, after = make(0, 1)
            self.assertEqual(first, second)
            self.assertEqual([(e.action, e.reward) for e in x], [(e.action, e.reward) for e in y])
            self.assertTrue(all(a != b for a, b in zip(before[:16], after[:16])))
            self.assertEqual(before[16:], after[16:])
