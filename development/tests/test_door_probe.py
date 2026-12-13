"""Integrity and arithmetic of the exposed local door problem, not performance thresholds."""

import unittest
from collections import Counter

from eval.scripts.door_probe import (
    BLOCKS,
    CHANGE,
    END,
    PROBES,
    RETURN,
    WORLDS,
    Scene,
    block,
    episode,
    summarize,
)
from research.revision import Revision


class RevisionTests(unittest.TestCase):
    def test_learning_uses_only_the_chosen_action_and_origin_bit(self):
        agent = Revision(1, 9, ("cue",))
        x = (0.0, 0.5)
        a = agent.step(x)
        with self.assertRaises(RuntimeError):
            agent.step(x)
        with self.assertRaises(ValueError):
            agent.learn((1.0, 0.5))
        agent.learn((1.0, 1.0))
        with self.assertRaises(RuntimeError):
            agent.learn((1.0, 1.0))
        before = agent.last_decision
        agent.step((1.0, 1.0))
        self.assertEqual(agent.last_decision.probabilities, (0.5, 0.5))  # new bit was never tried
        agent.learn((0.0, 0.0))
        agent.step((0.0, 0.0))
        self.assertEqual(agent.last_decision.probabilities[a], 0.75)
        self.assertEqual(agent.last_decision.probabilities[1 - a], 0.5)
        self.assertEqual(before.probabilities, (0.5, 0.5))

    def test_prequential_penalty_for_a_wrong_prediction(self):
        agent = Revision(1, 12, ("pool", "cue"))
        a = agent.step((0.0, 0.5))
        agent.learn((1.0, 1.0))
        self.assertEqual(agent.step((1.0, 1.0)), a)
        # New cue: pool expects .75, split expects .50. This failure is
        # twice as likely under the split, not under the updated counts.
        agent.learn((0.0, 0.0))
        agent.step((0.0, 0.0))
        pool, cue = agent.last_decision.experts
        self.assertAlmostEqual(cue.weight / pool.weight, 2.0)
        self.assertAlmostEqual(agent.last_decision.probabilities[a], 0.5 / 3 + 0.75 * 2 / 3)

    def test_window_is_over_trials_not_per_door(self):
        agent = Revision(3, 0)
        x = (0.0, 0.0, 0.0, 0.5)
        for _ in range(11):
            agent.step(x)
            x = (0.0, 0.0, 0.0, 1.0)
            agent.learn(x)
        agent.step(x)
        pool, recent, *_ = agent.last_decision.experts
        self.assertEqual(sum(map(sum, pool.counts)), 11)
        self.assertEqual(sum(map(sum, recent.counts)), 8)

    def test_initial_mass_per_family_not_per_sensor(self):
        agent = Revision(3, 1)
        agent.step((0.0, 0.0, 0.0, 0.5))
        pool, recent, *cues = agent.last_decision.experts
        self.assertAlmostEqual(sum(c.weight for c in cues), pool.weight)
        self.assertAlmostEqual(pool.weight, recent.weight)


class SceneTests(unittest.TestCase):
    def test_counterbalancing_and_matched_potential_outcomes(self):
        layout = Counter()
        for i in range(BLOCKS):
            s = Scene(i)
            layout[s.door, s.sensor, s.invert] += 1
            self.assertEqual(sum(s.signal[RETURN:]), (END - RETURN) // 2)
            self.assertEqual(s.signal[RETURN], 0)
            for a in (0, 1):
                for t in range(CHANGE + 1):
                    self.assertEqual(len({s.payoff(w, t, a) for w in WORLDS}), 1)
                for t in range(RETURN):
                    self.assertEqual(s.payoff("reversal", t, a), s.payoff("signal", t, a))
                self.assertNotEqual(s.payoff("reversal", RETURN, a), s.payoff("signal", RETURN, a))
            for signal, nuisance in PROBES:
                obs = s.observation(END, 0, (signal, nuisance))
                self.assertEqual(len(obs), 4)
                self.assertEqual(obs[s.sensor], signal ^ s.invert)
                self.assertEqual(obs[s.distractor], nuisance)
                self.assertEqual(obs[-1], 0.0)
        self.assertEqual(len(layout), 12)
        self.assertEqual(set(layout.values()), {5})

    def test_all_policies_obey_first_return_bound(self):
        rows = block(0)
        for policy, report in summarize(rows)["policies"].items():
            worlds = report["by_world"]
            hits = sum(worlds[w]["first_return_correct"] for w in ("reversal", "signal"))
            self.assertEqual(hits, 1, policy)

    def test_probe_does_not_train_on_other_probes(self):
        trace = []
        result = episode(Scene(3), "mixture", "signal", trace)
        probes = [r for r in trace if r["t"] == END]
        self.assertEqual(len(probes), len(PROBES))
        first = probes[0]["decision"]["experts"]
        for p in probes:
            experts = p["decision"]["experts"]
            self.assertEqual(sum(map(sum, experts[0]["counts"])), END)
            self.assertEqual([e["weight"] for e in experts], [e["weight"] for e in first])
            self.assertEqual(p["observation"][-1], int(result.rewards[-1]))
