"""What makes a cue valuable: unequal actions after observing it, not prediction alone."""

import unittest
from collections import Counter
from copy import deepcopy
from itertools import pairwise, product

from eval.scripts.look_probe import HIGH, KINDS, Look, Tape, committed, model


class InstrumentalInformation(unittest.TestCase):
    def test_matched_totals_do_not_reveal_the_useful_channel(self):
        for i in range(4):
            scene = Look(i)
            for kind in KINDS:
                tape = Tape(scene, False)
                tape.train(scene, kind)
                self.assertEqual(tape.visits, [[40, 40], [40, 40]])
                earned = Counter()
                for start, signal, meal in zip(tape.rows[::3], tape.rows[1::3], tape.rows[2::3]):
                    earned[start[1]] += start[2] + signal[2] + meal[2]
                self.assertEqual(earned[scene.inspect], 40)
                self.assertEqual(earned[1 - scene.inspect], 56)
                branches = [deepcopy(tape).revalue(scene, high) for high in HIGH]
                for high, history in zip(HIGH, branches):
                    self.assertTrue(all(a.destination == b.origin for a, b in pairwise(history)))
                    self.assertEqual(history[:480], branches[0][:480])
                    self.assertEqual(sum(r.reward for r in history[480:]), 80)
                    self.assertEqual(history[-1].reward, 0)
                    self.assertEqual(
                        [(r.origin, r.action) for r in history], [(r.origin, r.action) for r in branches[0]]
                    )
                    paid = sum(r.reward for r in history[480:] if r.origin[scene.order[5]] ^ scene.mask[5])
                    self.assertEqual(paid, round(80 * high))

    def test_same_signal_can_be_instrumental_or_uncontrollable(self):
        scene = Look(2)
        for cue in (0, 1):
            guide = [scene.food("guide", 1, cue, b, 0) for b in (0, 1)]
            forecast = [scene.food("forecast", 1, cue, b, 0) for b in (0, 1)]
            self.assertEqual(sum(guide), 1)
            self.assertEqual(guide[cue ^ scene.polarity], 1)
            self.assertEqual(forecast[0], forecast[1])
            for kind in KINDS:
                for h in (0, 1):
                    self.assertEqual(scene.food(kind, 0, cue, 0, h), h)
                    self.assertEqual(scene.food(kind, 0, cue, 1, h), h)
        self.assertNotEqual(scene.food("forecast", 1, 0, 0, 0), scene.food("forecast", 1, 1, 0, 0))

    def test_free_actor_and_frozen_first_plan_agree(self):
        scene = Look(13)
        scene.training = scene.training[:8]
        scene.samples = scene.samples[:6]
        tape = Tape(scene, True)
        tape.train(scene, "guide")
        history = tape.revalue(scene, 0.6)
        self.assertEqual(len(history), 3 * len(scene.training) + len(scene.samples))
        graph = model(history)
        for bits in product((0, 1), repeat=3):
            start = scene.observe(0, *bits)
            self.assertEqual(tape.learner.forecast(start), graph.at(start))

    def test_precommitting_cannot_improve_the_same_map(self):
        scene = Look(48)
        tape = Tape(scene, False)
        tape.train(scene, "guide")
        graph = model(tape.revalue(scene, 0.8))
        x = scene.observe(0, 0, 0, 0)
        for d in graph.outcomes:
            self.assertAlmostEqual(max(graph.shorter.at(dict(d.conditions)).scores), d.value)
        for fixed, adaptive in zip(committed(graph, x), graph.at(x).scores):
            self.assertLessEqual(fixed, adaptive + 1e-12)
