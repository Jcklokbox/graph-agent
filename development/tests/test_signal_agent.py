"""The value of an answer depends on which response it can change."""

import pickle
import unittest
from dataclasses import FrozenInstanceError
from itertools import product
from math import exp, log, prod
from random import Random

from research.signal_agent import Doubt, Law, Reopened, SignalAgent, values


class EvidenceTests(unittest.TestCase):
    def test_linear_update_matches_explicit_change_date_sum(self):
        doubt = Doubt()
        seq = [0.8, 0.9, 0.1, 0.02, 0.4, 0.6, 0.1, 0.8]
        for n, p in enumerate(seq, 1):
            doubt.observe(p)
            broken = sum(prod(seq[: k - 1]) * 0.5 ** (n - k + 1) / (k * (k + 1)) for k in range(1, n + 1))
            best = max(prod(seq[:n]), 0.5**n)
            self.assertAlmostEqual(exp(doubt.evidence), broken / best)

    def test_surprises_require_a_previously_predictive_law(self):
        for p in (0.01, 0.5, 0.99):
            doubt = Doubt()
            self.assertFalse(any(doubt.observe(p) for _ in range(1000)))
        self.assertFalse(doubt.observe(0.01))
        self.assertTrue(any(doubt.observe(0.01) for _ in range(12)))
        self.assertGreater(doubt.evidence, log(20))

    def test_prior_event_is_optional_not_always_privileged(self):
        useless = Law()
        useful = Law()
        for _ in range(20):
            for outcome in (0, 1):
                for signal in (0, 1):
                    useless.learn((1, signal), outcome)
                    useful.learn((1, signal), signal)
        self.assertLess(useless.split, 0.3)
        self.assertGreater(useful.split, 0.99)
        self.assertAlmostEqual(useless.predict((1, 1)), useless.predict((1, 0)))
        self.assertGreater(useful.predict((1, 1)) - useful.predict((1, 0)), 0.95)


class AnswerTests(unittest.TestCase):
    def test_perfect_forecast_can_be_worth_nothing(self):
        self.assertEqual(values(0.5, (0.0, 0.0), (1.0, 1.0)), (0.5, 0.5))
        self.assertEqual(values(0.5, (1.0, 0.0), (0.0, 1.0)), (0.5, 1.0))
        self.assertEqual(values(0.2, (1.0, 0.0), (0.0, 1.0)), (0.8, 1.0))

    def test_query_is_read_only_and_one_outcome_adds_one_link(self):
        a = SignalAgent(2, 1)
        with self.assertRaises(RuntimeError):
            a.learn((1, 0, 1))
        x = (1, 1, 0.5)
        before = pickle.dumps(a)
        a.offer(x[:-1])
        self.assertEqual(before, pickle.dumps(a))
        choice = a.step(x)
        record = a.last_decision
        report = record.explain()
        self.assertEqual(a.events, 0)
        self.assertEqual(a.laws, {})
        with self.assertRaises(RuntimeError):
            a.step(x)
        with self.assertRaises(ValueError):
            a.learn(x)
        with self.assertRaises(FrozenInstanceError):
            record.offer.previous = (0, 1)
        a.learn((1, 0, 1))
        self.assertEqual(a.previous, (choice, 1))
        self.assertEqual(a.events, 1)
        self.assertEqual(a.links[(1, 1)][(1, 0)], 1)
        self.assertEqual(record.explain(), report)
        self.assertEqual(a.laws[((1, 1), choice)].shared.wins, 1)

    def test_pay_for_the_answer_not_for_a_future_reconstruction(self):
        agent = SignalAgent(1, 3, sample=False, revision=None)
        # A controlled history. The immediate cost of choosing action 1 is 0.20.
        events = list(product((0, 1), (0, 1), range(10), (0, 1))) * 4
        Random(97).shuffle(events)
        for a, b, u, dummy in events:
            y = int(u < (5 if a else 7))
            r = int(b == y) if a else dummy
            agent._record((0,), a, y, (1,))
            agent._record((1,), b, r, (0,))
        forecast = agent.offer((0,))
        self.assertGreater(forecast.now[0], forecast.now[1])
        self.assertGreater(forecast.options[1].information, 0.4)
        self.assertEqual(forecast.ties, (1,))
        agent.anticipate = False
        self.assertEqual(agent.offer((0,)).ties, (0,))
        agent.anticipate = True
        self.assertEqual(agent.step((0, 0)), 1)
        for y in (0, 1):
            copy = pickle.loads(pickle.dumps(agent))
            copy.learn((1, y))
            self.assertEqual(copy.step((1, y)), y)


class ScopeTests(unittest.TestCase):
    def test_only_unambiguous_predecessors_follow_a_failed_answer(self):
        agent = SignalAgent(2, 0, revision="path")
        origin, answer, mixed, other = (0, 0), (0, 1), (1, 0), (1, 1)
        for a in (0, 1):
            agent._record(origin, a, 1, answer)
            agent._record(answer, a, 1, mixed)
            agent._record(mixed, a, 1, answer if a else other)
            agent._record(other, a, 1, origin)
        before = pickle.dumps(agent.links)
        agent._revise(answer)
        self.assertEqual(set(agent.laws), set(product((mixed, other), (0, 1))))
        self.assertEqual(pickle.dumps(agent.links), before)
        self.assertEqual(set(agent.doubts), {mixed, other})

    def test_reopening_keeps_only_one_old_law_and_rewards_correct_predictions(self):
        old = Law()
        for _ in range(100):
            old.learn(None, 1)
        pair = Reopened(old)
        for _ in range(5):
            pair.learn(None, 1)
        self.assertIs(pair.stronger(), old)
        for _ in range(10):
            pair.learn(None, 0)
        self.assertIs(pair.stronger(), pair.fresh)
        self.assertIs(Reopened(pair).old, pair.fresh)
        self.assertIsInstance(Reopened(pair).old, Law)


class LearnedArrivalTests(unittest.TestCase):
    def test_an_untried_action_uses_observed_places_not_imaginary_events(self):
        agent = SignalAgent(2, 0, linked=True)
        for y in ((1, 0), (1, 0), (1, 1)):
            agent._record((0, 0), 0, 1, y)
        before = pickle.dumps(agent)
        choices = agent.offer((0, 0)).options
        expected = {(1, 0): 2 / 3, (1, 1): 1 / 3}
        for option in choices:
            self.assertEqual({r.destination: r.probability for r in option.replies}, expected)
        self.assertEqual(before, pickle.dumps(agent))
        self.assertEqual(agent.events, 3)

    def test_distinct_routes_can_beat_an_immediate_treat(self):
        agent = SignalAgent(2, 0, sample=False, linked=True, revision=None)
        start = (0, 0)
        for i in range(80):
            a = i % 2
            y = (a, 1)
            agent._record(start, a, int(a and i % 8 == 1), y)
            agent._record(y, i // 2 % 2, 1 - a, start)
        offer = agent.offer(start)
        self.assertLess(offer.now[0], offer.now[1])
        self.assertEqual(offer.ties, (0,))
        for a, option in enumerate(offer.options):
            probs = {r.destination: r.probability for r in option.replies}
            self.assertAlmostEqual(sum(probs.values()), 1)
            self.assertGreater(probs[(a, 1)], 0.99)
        self.assertEqual(agent.links[start].total(), 80)


class LinkRevisionTests(unittest.TestCase):
    def test_only_the_failed_origin_reopens_retaining_the_new_observation_once(self):
        agent = SignalAgent(2, 1, revision=None, linked=True, revise_links=True)
        x, other = (0, 0), (1, 0)
        for i in range(48):
            a = i % 2
            agent._record(x, a, 0, (a, 1))
            agent._record(other, a, 1, other)
        self.assertEqual(agent.motion.revisions, [])
        for i in range(32):
            a = i % 2
            target = (1 - a, 1)
            agent._record(x, a, 0, target)
            if agent.motion.revisions:
                break
        self.assertEqual(len(agent.motion.revisions), 1)
        self.assertEqual(agent.links[x], {target: 1})
        self.assertEqual(agent.links[other], {other: 48})
        self.assertEqual(agent.motion.events, agent.events)
        self.assertEqual(agent.motion.by_origin[x], 0)
        self.assertAlmostEqual(agent.motion.log_ratio, agent.motion.by_origin[other])
        self.assertEqual(sum(agent.laws[x, b].shared.losses for b in (0, 1)), 49 + i)
        self.assertEqual(agent.restarts, [])

    def test_link_change_requires_a_link_model(self):
        with self.assertRaises(ValueError):
            SignalAgent(2, 1, revise_links=True)

    def test_reference_can_vary_with_the_past(self):
        pair = [(0.8, 0.3), (0.95, 0.4), (0.1, 0.8), (0.02, 0.7)]
        d = Doubt()
        for p, q in pair:
            d.observe(p, q)
        ratio = sum(prod(q / p for p, q in pair[k - 1 :]) / (k * (k + 1)) for k in range(1, len(pair) + 1))
        self.assertAlmostEqual(exp(d.log_ratio), ratio)
