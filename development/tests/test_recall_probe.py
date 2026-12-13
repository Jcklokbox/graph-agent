"""What evidence survives each temporal readout? No model scores are assumed."""

import unittest
from collections import Counter
from itertools import product

from eval.scripts.recall_probe import BANKS, ORDERS, PAYLOADS, Sequence, move_to_front, read, shifted_training
from research.traces import Traces


class Recall(unittest.TestCase):
    def test_equal_input_width_and_stable_first_last_endpoints(self):
        memory = Traces(4, 14)
        old = [0, 1, 0, 1]
        memory.see(old)
        old[2] = 1
        for _ in range(50):
            memory.see((1, 1, 1, 0))
        memory.see((0, 0, 1, 1))
        values = memory.read((0,) * 4)
        self.assertEqual(len(values), 116)
        self.assertEqual(len(memory.window), 14)
        self.assertEqual(values["first(x0=0):x2"], 0)
        self.assertEqual(values["last(x0=0):x2"], 1)
        self.assertEqual(values["lag1:x2"], 1)
        self.assertEqual(len(memory.read((0,) * 4, window=False)), 60)
        self.assertEqual(len(memory.read((0,) * 4, events=False)), 60)
        with self.assertRaises(ValueError):
            memory.see((1, 2, 3, 4))

    def test_each_control_loses_information_the_other_preserves(self):
        for i, q, order in product(range(8), (0, 1), ORDERS):
            scene = Sequence(i)
            row = (0, 1, 1, 0, 0, 1, q)
            index = 2 * (q ^ scene.route)
            for world, start, blind, visible in (
                ("events", index, "window", "events"),
                ("clock", 4, "events", "window"),
            ):
                swapped = list(row)
                swapped[start : start + 2] = swapped[start : start + 2][::-1]
                a = scene.trial(row, order, 40, 0)
                b = scene.trial(swapped, order, 40, 0)
                self.assertEqual(a[1], b[1])
                self.assertEqual(Counter(a[0]), Counter(b[0]))
                self.assertEqual(read(a, blind), read(b, blind))
                self.assertNotEqual(read(a, visible), read(b, visible))
                self.assertNotEqual(scene.correct(row, world), scene.correct(swapped, world))
                other = "events" if world == "clock" else "clock"
                self.assertEqual(scene.correct(row, other), scene.correct(swapped, other))
                for inputs, values in ((a, row), (b, swapped)):
                    raw_q = inputs[1][scene.order[3]]
                    name = scene.requested(world, raw_q)
                    content = read(inputs, "both")[name] ^ scene.mask[2]
                    self.assertEqual(content ^ scene.flip, scene.correct(values, world))

    def test_only_the_long_probes_are_outside_the_training_duration(self):
        scene = Sequence(12)
        train = list(scene.training())
        self.assertEqual(Counter((row, a) for row, _, a, _ in train), Counter(product(PAYLOADS, (0, 1))))
        self.assertEqual({len(past) for _, (past, _), _, _ in train}, set(range(10, 15)))
        short = scene.trial(PAYLOADS[5], ORDERS[0], 2, 1)
        long = scene.trial(PAYLOADS[5], ORDERS[0], 40, 1)
        self.assertEqual((len(short[0]), len(long[0])), (12, 50))
        self.assertEqual(short[1], long[1])
        for bank in BANKS:
            self.assertEqual(tuple(read(short, bank)), tuple(read(long, bank)))

    def test_old_early_registers_alias_but_a_neutral_prefix_can_separate_them(self):
        def traces(scene, trial):
            data = read(trial, "events")

            def first(j, marker):
                return data[f"first(x{scene.order[j]}={marker ^ scene.mask[j]}):x{scene.order[2]}"]

            return first(scene.late, 1), first(1 - scene.late, 0)

        for i in range(8):
            scene = Sequence(80 + i)
            early = scene.late
            for _, trial, _, _ in scene.training():
                self.assertEqual(*traces(scene, trial))
            row = (1, 0, 1, 0, 1, 1, early ^ scene.route)
            original = scene.trial(row, ORDERS[0], 40, 0)
            moved = move_to_front(original, 4)
            self.assertNotEqual(*traces(scene, moved))
            self.assertEqual(read(original, "window"), read(moved, "window"))
            self.assertEqual(Counter(original[0]), Counter(moved[0]))
            with self.assertRaises(ValueError):
                move_to_front(original, 3)

    def test_shifted_training_preserves_evidence_except_for_frame_order(self):
        scene = Sequence(1234)
        control = list(scene.training())
        self.assertEqual(shifted_training(scene, 0), control)
        changes = 0
        for a, b in zip(control, shifted_training(scene, 32), strict=True):
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[2:], b[2:])
            self.assertEqual(a[1][1], b[1][1])
            self.assertEqual(Counter(a[1][0]), Counter(b[1][0]))
            self.assertEqual(a[1][0][-6:], b[1][0][-6:])
            changes += a != b
        self.assertEqual(changes, 32)
