"""Contract tests for the opt-in policy. No hidden benchmark thresholds here."""

import json
import math
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError
from random import Random

from graph_agent.__main__ import example
from graph_agent.revisit import RevisitAgent, _Claim, _Cue, _Returns, _Row


class ChoiceTests(unittest.TestCase):
    def test_round_trip(self):
        agent = RevisitAgent(n_inputs=4, n_actions=3, value_index=1, seed=5)
        x = [0, 0.5, 1, 1]
        with self.assertRaises(RuntimeError):
            agent.learn(x)
        chosen = agent.step(x)
        record = agent.last_decision
        self.assertIn(chosen, record.ties)
        self.assertEqual(record.ties, (0, 1, 2))
        with self.assertRaises(FrozenInstanceError):
            record.action = 2
        with self.assertRaises(RuntimeError):
            agent.step(x)
        with self.assertRaises(ValueError):
            agent.learn([0, 2, 1, 0])
        x[0] = 1
        agent.learn([0, 0.375, 0, 1])
        self.assertIs(agent.last_decision, record)
        self.assertEqual(agent.events, 1)
        self.assertEqual(agent.sites[0, 1, 1].previous, (chosen, 0.375))
        for row in agent.views.rows:
            self.assertEqual(sum(row.trials), 1)
            self.assertEqual(sum(row.wins), 0.375)
            self.assertEqual(row.trials[chosen], 1)
        with self.assertRaises(RuntimeError):
            agent.learn(x)

    def test_invalid_inputs_do_not_consume_a_choice(self):
        for config in [(1, 3, 0), (2, 1, 0), (2, 3, 2), (4, 2, -1)]:
            with self.assertRaises(ValueError):
                RevisitAgent(*config)
        a = RevisitAgent(2, 2, 1)
        for x in ([0.4, 1], [0, 2], [0], [1, float("nan")]):
            with self.assertRaises(ValueError):
                a.step(x)
        self.assertEqual(a.events, 0)
        self.assertIsNone(a.last_decision)
        for t in range(50):
            a.step([0, 0.5])
            a.learn([0, t % 2])

    def test_anonymous_permutations_preserve_scores(self):
        # Tie randomness is coupled; the permutations themselves are invisible.
        rename = (2, 0, 3, 1)

        class Match:
            def choice(self, ties):
                self.assertion(rename[left.last_decision.action], ties)
                return rename[left.last_decision.action]

        left = RevisitAgent(4, 4, 0, seed=20)
        right = RevisitAgent(4, 4, 2, seed=718)
        right.rng = Match()
        right.rng.assertion = self.assertIn

        def recode(x):
            r, a, b, c = x
            return (1 - c, a, r, 1 - b)

        rng = Random(471)
        x = (0.5, 0, 1, 0)
        for _ in range(250):
            a = left.step(x)
            self.assertEqual(right.step(recode(x)), rename[a])
            for i, j in enumerate(rename):
                self.assertAlmostEqual(left.last_decision.scores[i], right.last_decision.scores[j])
            x = (rng.choice((0.0, 0.42, 0.61, 1.0)), rng.randrange(2), rng.randrange(2), rng.randrange(2))
            left.learn(x)
            right.learn(recode(x))

    def test_actual_scores_and_cli_agree(self):
        agent = RevisitAgent(6, 3, 5, seed=7)
        for _, d, _ in example(agent, 38):
            self.assertAlmostEqual(sum(d.memory_votes), 1.0)
            self.assertIn(d.action, d.ties)
            for i, value in enumerate(d.scores):
                self.assertTrue(math.isfinite(value))
                self.assertAlmostEqual(value, d.forecast[i] + d.on_return[i] + d.via_motion[i] + d.revisit[i])
        command = [sys.executable, "-m", "graph_agent", "--policy", "revisit", "--step", "37", "--json"]
        snapshot = json.loads(subprocess.check_output(command, text=True))
        self.assertEqual(snapshot["action"], d.action)
        self.assertEqual(snapshot["scores"], list(d.scores))
        self.assertEqual(snapshot["ties"], list(d.ties))
        self.assertEqual(snapshot["before_clock"], list(d.before_clock))
        self.assertIs(snapshot["recheck"], d.recheck)


class MemoryTests(unittest.TestCase):
    def test_neglect_is_not_a_positive_outcome(self):
        trial = _Row(4)
        trial.visit(3, 0.0, 0.95)
        low = trial.rate(3)
        for i in range(30):
            trial.visit(i % 3, 0.9, 0.95)
        self.assertEqual(trial.wins[3], 0.0)
        self.assertEqual(trial.missed[3], 30)
        self.assertAlmostEqual(trial.trials[3], 0.95**30)
        self.assertTrue(low < trial.rate(3) < 0.5)

    def test_fractional_outcome_has_unit_mass(self):
        memory = _Returns(3, True)
        memory.learn((1, 0.25), 2, 0.73, 0.95)
        self.assertEqual([row.trials[2] for row in memory.rows], [0, 0, 0.75, 0.25, 0, 0])
        self.assertAlmostEqual(sum(row.wins[2] for row in memory.rows), 0.73)

    def test_unknown_readings_are_not_a_vote(self):
        cue = _Cue(((0, 1), (1, 0)))
        default = (0.61, 0.39)
        self.assertIs(cue.read(None, default), default)
        cue.learn(0, 0, 1)
        self.assertIs(cue.read(0, default), default)
        p, q = cue.read(1, default)
        self.assertLess(p, q)
        self.assertAlmostEqual(p + q, 1.0)

    def test_price_direction_is_observable(self):
        agent = RevisitAgent(2, 3, 1, price=0.08)
        first = agent.step([0, 0.5])
        for t in range(80):
            agent.learn([0, int(agent.last_decision.action == first)])
            agent.step([0, 1])
            d = agent.last_decision
            if d.recheck:
                self.assertNotEqual(d.action, first)
                self.assertGreater(d.before_revisit[first], d.before_revisit[d.action])
                return
        self.fail("Never made an exploratory reversal")


class CreditTests(unittest.TestCase):
    def test_selecting_different_actions_is_not_evidence_for_carry(self):
        memory = _Returns(2, False)
        for _ in range(12):
            memory.learn((0, 1), 0, 1.0, 1.0)
            memory.learn((1, 1), 1, 0.0, 1.0)
        self.assertEqual(memory.support(), 0.0)
        # The SAME action now gives a different result by history.
        for _ in range(12):
            memory.learn((1, 1), 0, 0.0, 1.0)
        self.assertGreater(memory.support(), 0.9)

    def test_identical_rates_have_no_effect(self):
        memory = _Returns(2, True)
        for _ in range(5):
            for h in range(2):
                for r in range(2):
                    for y in range(2):
                        memory.learn((h, r), 0, float(y), 1.0)
        self.assertEqual(memory.support(), 0.0)

    def test_an_unused_edge_is_not_a_never_used_action(self):
        memory = _Returns(2, False)
        for _ in range(9):
            memory.learn((0, 1), 1, 0.0, 0.95)
            memory.learn((1, 0), 0, 1.0, 0.95)
        _, _, bonus, stay = memory.predict((0, 1), (0.5, 0.5), 0.04)
        self.assertEqual(stay, [1.0, 0.0])
        self.assertAlmostEqual(bonus[0], 0.12)
        self.assertEqual(bonus[1], 0.0)

    def test_fractional_outcome_retest_is_an_overlap(self):
        memory = _Returns(2, True)
        prev = (0, 0.25)
        p, _, bonus, stay = memory.predict(prev, (0.75, 0.6), 0.04)
        self.assertEqual(p, (0.75, 0.6))
        self.assertEqual(stay, [0.375, 0.0])
        self.assertEqual(bonus, [0.0, 0.0])

    def test_turning_off_price_still_admits_model_disagreement(self):
        agent = RevisitAgent(4, 2, 3, seed=50, price=0.0)
        ambiguous = False
        for t in range(48):
            x = (t % 2, t // 2 % 2, t // 4 % 2, 0.5)
            a = agent.step(x)
            d = agent.last_decision
            self.assertFalse(d.recheck)
            self.assertEqual(d.revisit, d.without_age)
            ambiguous |= max(d.without_age) > 0.01
            agent.learn((*x[:3], int(a == t % 2)))
        self.assertTrue(ambiguous)


class RetestTests(unittest.TestCase):
    def test_paid_counterevidence_reduces_the_old_vote(self):
        def reconsider(reward):
            row = _Claim(2)
            for _ in range(3):
                row.visit(1, 0.0, 0.5)
            row.visit(0, 1.0, 0.5)
            # Old average .125 and neutral .5, each at weight .5.
            self.assertAlmostEqual(row.rate(1), 0.3125)
            self.assertEqual(row.trials[1], 3)
            row.visit(1, reward, 0.5)
            self.assertEqual(row.survival[1], 1.0)
            return row.trials[1]

        self.assertAlmostEqual(reconsider(1.0), 1.0 + 3 * 0.125 / (0.5 + 0.125))
        self.assertAlmostEqual(reconsider(0.0), 1.0 + 3 * 0.875 / (0.5 + 0.875))

    def test_no_dormancy_recovers_ordinary_counts(self):
        left, right = _Claim(3), _Row(3)
        for t in range(160):
            for row in (left, right):
                row.visit(t % 3, (t % 7) / 6.0, 1.0)
            self.assertEqual(left.trials, right.trials)
            self.assertEqual(left.wins, right.wins)
            for a in range(3):
                self.assertAlmostEqual(
                    left.rate(a), (right.wins[a] + 0.5 * left.strength) / (right.trials[a] + left.strength)
                )

    def test_group_strength_matches_the_within_action_variances(self):
        row = _Claim(2)
        samples = ((0.75, 0.75, 0.75), (0.125, 0.25, 0.625, 0.875))
        upper = residual = 0.25
        for a, values in enumerate(samples):
            for r in values:
                row.visit(a, r, 1.0)
            mean = sum(values) / len(values)
            upper += len(values) * mean * (1.0 - mean)
            residual += sum((x - mean) ** 2 for x in values)
        self.assertAlmostEqual(row.strength, residual / upper)

    def test_binary_meter_preserves_every_bit_of_the_original_rate(self):
        row = _Claim(4)
        rng = Random(52)
        for _ in range(400):
            row.visit(rng.randrange(4), rng.randrange(2), 0.95)
            self.assertEqual(row.strength, 1.0)
            for a in range(4):
                p = (row.wins[a] + 0.5) / (row.trials[a] + 1.0)
                self.assertEqual(row.rate(a), 0.5 + row.survival[a] * (p - 0.5))

    def test_a_paid_retest_can_beat_a_reliable_incumbent(self):
        row = _Claim(2)
        row.visit(0, 0.2, 0.95)
        for _ in range(90):
            row.visit(1, 0.82, 0.95)
        self.assertLess(row.rate(0), row.rate(1))
        row.visit(0, 0.94, 0.95)
        self.assertGreater(row.rate(0), row.rate(1))
        self.assertGreater(row.strength, 0)
        self.assertLessEqual(row.strength, 1)

    def test_current_contrast_and_action_are_not_an_oracle(self):
        agent = RevisitAgent(4, 3, 3, seed=2, retention=1.0)
        for t in range(32):
            frame = (t % 2, t // 2 % 2, t // 4 % 2)
            action = agent.step((*frame, 0.5))
            predictions = list(agent.views.targets)
            before = [sum(row.trials) for target, row in predictions]
            agent.learn((*frame, t % 2))
            self.assertAlmostEqual(sum(agent.views.weights), 1.0)
            for (target, row), n in zip(predictions, before, strict=True):
                self.assertEqual(sum(row.trials), n + 1)
                self.assertEqual(row.missed[int(action != target)], 0)

    def test_report_reuses_only_the_remembered_column(self):
        agent = RevisitAgent(4, 2, 3)
        i = agent.questions.index((0, 1, 1))
        first = agent._site((0, 0, 1))
        second = agent._site((0, 1, 1))
        third = agent._site((0, 0, 0))
        self.assertIsNot(first, second)
        self.assertIs(first.cues[i], second.cues[i])
        self.assertIsNot(first.cues[i], third.cues[i])
        self.assertIsNot(first.models[0], second.models[0])


if __name__ == "__main__":
    unittest.main()
