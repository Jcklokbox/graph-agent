import unittest
from copy import copy
from dataclasses import replace
from itertools import product

from eval.scripts.life_meadow import SITES, Meadow, Opportunity, Result, Sample, live
from research.draw_agent import DrawOffer
from research.life_agent import Lifetimes


class Constant:
    def __init__(self, a):
        self.action = a
        self.seen = []

    def step(self, x):
        self.seen.append(x)
        return self.action

    def learn(self, y):
        self.seen.append(y)


class TestMeadow(unittest.TestCase):
    def test_only_the_tried_option_can_reveal_change(self):
        world = Meadow(2, start=2200000)
        site = SITES[0]
        u = next(e.incumbent for e in world.events if e.role == site)
        altered = copy(world)
        altered.events = [replace(e, high=not e.high) if e.role == site else e for e in world.events]
        for choice in (u, 1 - u):
            a, b = Constant(choice), Constant(choice)
            live(0, world, "test", a)
            live(0, altered, "test", b)
            self.assertEqual(len(a.seen), 2 * len(world.events))
            self.assertEqual(a.seen == b.seen, choice == u)

    def test_unlabelled_frames_assign_no_action_and_retain_a_cue(self):
        world = Meadow(7, start=2200000)
        frames = {}
        sequence = []
        early = 0
        for e in world.events:
            frames.setdefault(e.role, set()).add(e.frame)
            if e.role == "cue":
                sequence = []
            if e.role == "answer":
                self.assertIn(len(sequence), range(2, 6))
                self.assertEqual(sequence[0].role, "cue")
                early += e.early
            sequence.append(e)
        self.assertEqual(early, 48)
        self.assertEqual(sum(map(len, frames.values())), 8)
        self.assertEqual(len(set.union(*frames.values())), 8)

    def test_permutation_reference_values_trial_allocation_not_quantity(self):
        for choices in product(range(2), repeat=4):
            row = Result(0, "test", SITES[0])
            for rich, u in zip((True, True, False, False), choices):
                row.observe(Opportunity((), row.role, 0.5, high=rich), u)
            expected = 0.3 * (sum(choices[:2]) - sum(choices[2:])) / 4
            self.assertAlmostEqual(row.allocation(), expected)

    def test_matched_draw_uses_the_same_ordinary_model(self):
        a = Sample(3)
        x = (0, 0, 0, 0.5)
        for t in range(8):
            a.step(x)
            x = (*x[:3], t % 2)
            a.learn(x)
        self.assertIsInstance(a.last_decision.offer, DrawOffer)
        self.assertIsInstance(a.places[x[:3]].ordinary, Lifetimes)
        self.assertEqual(a.motion.events, 8)
