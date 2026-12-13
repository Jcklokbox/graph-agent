"""Interventions alter opportunities, not the underlying contingency."""

import unittest
from copy import copy, deepcopy
from math import log1p, sqrt
from types import SimpleNamespace

from eval.scripts.collection_probe import (
    AMOUNTS,
    Collector,
    allocation,
    continue_trial,
    irrelevant_switches,
    pressure,
)
from eval.scripts.look_probe import Look, Tape


class Collection(unittest.TestCase):
    def test_only_the_actual_arrival_counts_and_neither_kind_of_tie_is_a_switch(self):
        def logged(kind, target, before, after):
            return SimpleNamespace(
                kind=kind, required=target * 8, choices=before + "0" * 7, ongoing=after + "1" * 7
            )

        rows = [
            logged("noise", "1", "1", "0"),
            logged("forecast", "0", "0", "1"),
            logged("noise", "0", "1", "0"),
            logged("noise", "0", "0", "0"),
            logged("noise", "1", ".", "0"),
            logged("forecast", "1", "1", "."),
            logged("guide", "0", "0", "1"),
        ]
        self.assertEqual(irrelevant_switches(rows), (2, 1, 2))

    def test_controlled_exposure_changes_only_access_to_evidence(self):
        scene = Look(6400)
        scripted = scene.training.copy()
        reference = [row[2] for row in allocation(scene, "random").training]
        sets = []
        for amount in AMOUNTS:
            other = allocation(scene, amount)
            self.assertEqual(other.samples, scene.samples)
            self.assertEqual([x[1::2] for x in other.training], [x[1::2] for x in scripted])
            self.assertEqual([x[3:] for x in other.training], [x[3:] for x in scripted])
            actions = [row[2] for row in other.training]
            self.assertEqual(actions, reference)
            if amount != "random":
                paid = {t for t, row in enumerate(other.training) if row[0] == scene.inspect}
                self.assertEqual(len(paid), amount)
                if sets:
                    self.assertLess(sets[-1], paid)
                sets.append(paid)
        self.assertEqual(scene.training, scripted)

    def test_unvisited_actions_leave_opposite_good_decisions_indistinguishable(self):
        def experience(scene, kind):
            tape = Tape(scene, False)
            tape.train(scene, kind)
            return tape.revalue(scene, 0.8)

        never = allocation(Look(6402), 0)
        self.assertEqual(experience(never, "guide"), experience(never, "forecast"))
        self.assertNotEqual(never.target("guide", 0.8), never.target("forecast", 0.8))

        always = allocation(Look(6403), 160)
        more_expensive = copy(always)
        more_expensive.training = [
            (a, cue, b, hidden, int(t % 5 < 2), error, noise)
            for t, (a, cue, b, hidden, _, error, noise) in enumerate(always.training)
        ]
        self.assertEqual(experience(always, "guide"), experience(more_expensive, "guide"))
        for scene, worth_it in ((always, True), (more_expensive, False)):
            price = sum(trip[4] for trip in scene.training) / len(scene.training)
            self.assertEqual(0.8 > 0.5 + price, worth_it)

    def test_active_scores_match_the_pre_outcome_decision(self):
        for grouping in ("grouped", "exact"):
            scene = Look(6401)
            scene.training = scene.training[:5]
            tape = Tape(scene, False)
            agent = Collector(scene.seed, grouping)
            tape.learner = agent
            tape.train(scene, "guide")
            x, chosen, _ = tape.rows[-1]
            self.assertEqual(len(agent.history), 14)
            self.assertEqual(agent.last_decision.action, chosen)
            self.assertEqual(agent.last_decision.scores, agent.scores(x))
            self.assertGreaterEqual(
                agent.last_decision.scores[chosen], agent.last_decision.scores[1 - chosen]
            )
            self.assertEqual(len(agent.history), 14)

    def test_even_pooled_actions_retain_real_attempt_counts_for_collection(self):
        for grouping in ("grouped", "exact"):
            agent = Collector(0, grouping)
            x = (*([0] * 6), 0)
            a = agent.step(x)
            first = agent.last_decision
            agent.learn(x)
            plan = agent.forecast(tuple(x[:-1]))
            self.assertEqual(*plan.scores)
            self.assertFalse(agent.model().current.separate)
            self.assertEqual(agent.step(x), 1 - a)
            self.assertEqual(first.scores, (1.5, 1.5))
            self.assertAlmostEqual(plan.scores[0], 0.75)
            self.assertAlmostEqual(agent.last_decision.scores[1 - a], 0.75 + 3 * sqrt(log1p(1) / 2))
        self.assertEqual(pressure((0, 0)), (0, 0))

    def test_continued_actor_takes_an_actual_step_and_keeps_alternatives_separate(self):
        scene = Look(6404)
        agent = Collector(scene.seed, "exact")
        first = deepcopy(agent).step((*scene.observe(0, 0, 0, 0), 0))
        scene.inspect = first
        chosen, replies, value = continue_trial(agent, scene, "guide", 0.9, ".")
        self.assertEqual(chosen, first)
        self.assertEqual(agent.pending[1], chosen)
        self.assertEqual(len(replies), 4)
        self.assertEqual(len(agent.history), 0)
        # With one observation and no prior training the response cannot
        # yet depend on the cue. Integrate both possible outcomes fairly.
        self.assertEqual(len(set(replies)), 1)
        self.assertAlmostEqual(value, 0.5)
        fresh = Collector(scene.seed, "exact")
        self.assertEqual(continue_trial(fresh, scene, "forecast", 0.9, "."), (first, "", 0.5))
        scene.inspect = 1 - first
        fresh = Collector(scene.seed, "exact")
        self.assertEqual(continue_trial(fresh, scene, "guide", 0.9, "."), (first, "", 0.7))
