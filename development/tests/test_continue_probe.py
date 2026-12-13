"""Audit continued experience without replacing the actor by a frozen plan."""

import unittest
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

from eval.behavior import vote
from eval.scripts.collection_probe import Collector
from eval.scripts.continue_probe import TRIPS, Draw, Intervention, Record, benchmarks, play, stream
from eval.scripts.look_probe import KINDS, Look, Tape
from research.distinctions import Attempt


class Script:
    """Always buy or always skip and return response 1; record every observation."""

    def __init__(self, x, a):
        self.history = [Attempt((), 0, 0, x)]
        self.last_decision = SimpleNamespace(scores=(0.5, 0.5))
        self.moves = iter((a, 1, 0) * TRIPS)
        self.arrivals = []

    def step(self, x):
        assert x == (*self.history[-1].destination, self.history[-1].reward)
        self.arrivals.append(x)
        return next(self.moves)

    def learn(self, y):
        self.history.append(Attempt((), 0, y[-1], y[:-1]))


class Continuation(unittest.TestCase):
    def test_payoffs_depend_on_the_actual_response_or_the_correct_hidden_source(self):
        for i, kind, paid in product(range(4), KINDS, (0, 1)):
            scene = Look(i)
            a = scene.inspect if paid else 1 - scene.inspect
            planned = Script(scene.observe(0, 0, 0, 0), a)
            trials = [
                Draw(cue, 1 - cue, (0, 0, 1, 0, 1, 0), 1, error)
                for cue, error in product((0, 1), (0.25, 0.85))
            ]
            preference, moves, rewards = play(planned, scene, kind, 0.8, trials)
            self.assertEqual(preference, ".")
            self.assertEqual(moves, f"{a}10" * 4)
            self.assertEqual(len(planned.arrivals), 12)
            self.assertEqual(rewards[::2], str(1 - paid) * 4)
            for t, draw in enumerate(trials):
                value = 1 - draw.cue
                if paid and kind == "guide":
                    value = int(1 == (draw.cue ^ scene.polarity))
                if paid and kind == "forecast":
                    value = draw.cue ^ scene.polarity
                self.assertEqual(int(rewards[2 * t + 1]), value ^ (draw.error_draw > 0.8))
                self.assertEqual(
                    planned.arrivals[3 * t + 1], (*scene.observe(1, paid, draw.cue, 0), 1 - paid)
                )
                self.assertEqual(planned.arrivals[3 * t + 2], (*scene.observe(2, 0, 1, value), 0))

    def test_the_first_choice_matches_the_original_actor_and_twins_do_not_share_updates(self):
        scene = Look(8837)
        scene.training = scene.training[:4]
        scene.samples = scene.samples[:5]
        for rule in ("exact", "grouped"):
            original, replay = Tape(scene, False), Tape(scene, False)
            for tape, cls in ((original, Collector), (replay, Intervention)):
                tape.learner = cls(scene.seed, rule)
                tape.train(scene, "guide")
                tape.revalue(scene, 0.9)
            agent = replay.learner
            self.assertEqual(agent.history, original.learner.history)
            last = agent.history[-1]
            first = original.learner.step((*last.destination, last.reward))
            frozen = vote(agent.forecast(last.destination).scores)
            twin = deepcopy(agent)
            twin.off = True
            trials = list(stream(scene.block))[:2]
            pref, actions, _ = play(agent, scene, "guide", 0.9, trials)
            self.assertEqual(pref, vote(original.learner.last_decision.scores))
            self.assertEqual(int(actions[0]), first)
            self.assertEqual(len(agent.history), len(twin.history) + 6)
            self.assertIsNone(agent.pending)
            self.assertEqual(play(twin, scene, "guide", 0.9, trials)[0], frozen)
            self.assertIsNone(twin.pending)
            self.assertEqual(len(agent.history), len(twin.history))

    def test_informed_control_knows_the_rates_but_cannot_see_which_draws_pay(self):
        rich_skip = Draw(0, 1, (0,) * 6, 1, 0.1)
        # Even with two actual rewards available by skipping, buy a guide
        # at .9 and .8. Never buy a forecast and never buy at .6.
        self.assertEqual(benchmarks(rich_skip), (2, 16 / 9))
        # With high error neither the good hidden food nor either purchased guide pays.
        bad_skip = Draw(1, 1, (0,) * 6, 0, 0.95)
        self.assertEqual(benchmarks(bad_skip), (0, 0))
        poor_food = Draw(1, 0, (0,) * 6, 0, 0.1)
        self.assertEqual(benchmarks(poor_food), (0, 2 / 9))

    def test_all_slots_and_both_real_rewards_are_counted(self):
        for block in (0, 1):
            trials = list(stream(block))
            self.assertEqual(len(trials), TRIPS)
            self.assertEqual(trials, list(stream(block)))
            record = Record(block, "noise", 0.9, "exact", 90, 100, ".", "011" * TRIPS, "11" * TRIPS)
            self.assertEqual(record.paid, TRIPS if block == 0 else 0)
            self.assertEqual(record.earned, 2)
