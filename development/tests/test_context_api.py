"""Contract and arithmetic, not benchmark-score assertions."""

import json
import math
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError, asdict, replace
from random import Random

from graph_agent._bills import Bill, RenewingRow, calibrate, warrant
from graph_agent.routes import ContextAgent, Memory


class StreamTests(unittest.TestCase):
    def test_round_trip(self):
        agent = ContextAgent(3, 3, 1, 13)
        x = [0, 0.5, 1]
        with self.assertRaises(RuntimeError):
            agent.learn(x)
        command = agent.step(x)
        record = agent.last_decision
        self.assertIn(command, record.ties)
        with self.assertRaises(FrozenInstanceError):
            record.action = 2
        with self.assertRaises(RuntimeError):
            agent.step(x)
        with self.assertRaises(ValueError):
            agent.learn([0, 2, 1])
        self.assertEqual(agent.events, 0)
        self.assertEqual(agent.average, 0)
        self.assertFalse(agent.trail)
        x[0] = 1
        agent.learn([0, 0.625, 1])
        with self.assertRaises(ValueError):
            agent.step(x)
        self.assertIsNone(agent.pending)
        self.assertIs(record, agent.last_decision)
        self.assertEqual(sum(agent.sites[0, 1].count), 1)
        self.assertEqual(list(agent.trail), [((0, 1), command, 0.625, record.ordinary.forecast[command])])
        self.assertEqual(agent.incoming[0, 1].row.wins, [0.625])
        self.assertEqual(agent.average, 0.625)
        agent.step([0, 0.625, 1])
        ledger = agent.trips[0, 1]
        self.assertEqual(ledger.visits, 1)
        self.assertFalse(ledger.previous)
        for bill in ledger.bills.values():
            self.assertEqual(sum(bill.personal.trials), 1)
            self.assertEqual(bill.personal.wins[command], 0.625)

    def test_same_anonymous_path(self):
        """A bijective sensor rename and bit complement do not reveal the task."""
        left = ContextAgent(4, 3, 3, 5)
        right = ContextAgent(4, 3, 1, 5)
        rng = Random(72)

        def recode(x):
            a, b, c, value = x
            return 1 - c, value, a, 1 - b

        first = (1, 1, 1, 0.5)
        for t in range(260):
            a = left.step(first)
            b = right.step(recode(first))
            self.assertEqual(a, b)
            self.assertEqual(left.last_decision.ties, right.last_decision.ties)
            for x, y in zip(left.last_decision.scores, right.last_decision.scores, strict=True):
                self.assertAlmostEqual(x, y, places=11)
            snap = left.last_decision
            raw = asdict(snap)
            frames = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
            end = frames[a] if t % 3 == 0 else rng.choice(frames)
            first = (*end, rng.random())
            left.learn(first)
            right.learn(recode(first))
            self.assertEqual(asdict(snap), raw)

    def test_cli(self):
        call = [sys.executable, "-m", "graph_agent", "--policy", "context", "--step", "37"]
        text = subprocess.check_output(call + ["--json"], text=True)
        record = json.loads(text)
        self.assertIn(record["action"], record["ties"])
        self.assertTrue(math.isclose(record["scores"][record["action"]], max(record["scores"])))


class CalibrationTests(unittest.TestCase):
    def test_means_are_not_pooled(self):
        a, b = Memory(1), Memory(1)
        for i in range(25):
            a.pay(i, 0.1)
        b.pay(24, 0.9)
        self.assertGreater(b.row.strength, a.row.strength)
        prices = calibrate({"a": a, "b": b}, ("a", "b"))
        self.assertLess(prices["a"], 0.2)
        self.assertGreater(prices["b"], b.row.estimate(0))
        c = Memory(1)
        for t in range(9):
            c.pay(t, t % 2)
        noisy = calibrate({"a": a, "c": c}, ("a", "c"))
        self.assertEqual(noisy["c"], c.row.estimate(0))

    def test_renewal_matches_mixture(self):
        row = RenewingRow(2)
        for v in (1, 1, 0, 1, 0):
            row.visit(0, v, 0.9)
        row.visit(1, 1, 0.6)
        # With one binary success, a stationary forecast p has Bayes
        # factor p/.5 against forgetting. Mix the two posterior means.
        prior = 0.6
        old = (3 + 0.5) / (5 + 1)
        preserve = prior * old / (prior * old + (1 - prior) * 0.5)
        mixed = preserve * (4 + 0.5) / (6 + 1) + (1 - preserve) * 0.75
        row.visit(0, 1, 0.9)
        self.assertAlmostEqual(row.estimate(0), mixed)
        self.assertEqual(row.survival[0], 1)

    def test_only_a_purchase_clears_the_warrant(self):
        row, peer = RenewingRow(2), RenewingRow(2)
        row.visit(0, 0.1, 0.95)
        peer.visit(0, 0.9, 0.95)
        self.assertEqual(warrant(row, peer, 0), 0)
        row.visit(1, 0.6, 0.95)
        self.assertGreater(warrant(row, peer, 0), 0)
        row.visit(0, 0.1, 0.95)
        self.assertEqual(warrant(row, peer, 0), 0)
        self.assertEqual(row.missed[0], 0)

    def test_encouragement_only_counters_below_average_local_experience(self):
        bill = Bill(2)
        key = (1, 0)
        for _ in range(12):
            bill.observe(0, 0.60, 0.95, (), 0.5)
            bill.observe(1, 0.75, 0.95, (), 0.5)
            bill.observe(1, 0.10, 0.95, (key,), 0.5)
            bill.observe(0, 0.95, 0.95, (key,), 0.5)
        protected = bill.quote("now", key, False, 1, 0.04, 0.5)
        low = bill.quote("now", key, False, 1, 0.04, 0.7)
        self.assertEqual(protected.stationary, low.stationary)
        self.assertEqual(protected.peer, low.peer)
        self.assertFalse(protected.eligible[0])
        self.assertTrue(low.eligible[0])
        self.assertEqual(protected.check[0], 0.0)
        self.assertGreater(low.check[0], 0.0)
        self.assertGreater(low.scores[0], protected.scores[0])
        self.assertEqual(protected.scores[1], low.scores[1])

    def test_mean_counts_intermediate_purchases_just_once(self):
        agent = ContextAgent(3, 2, 2)
        x = (0, 0, 0.5)
        for n, r in enumerate([0.0, 1.0, 0.75, 0.25, 0.5], 1):
            agent.step(x)
            x = (int(n % 2), int(n % 3 == 0), r)
            agent.learn(x)
            self.assertEqual(agent.events, n)
            self.assertAlmostEqual(agent.average, sum([0.0, 1.0, 0.75, 0.25, 0.5][:n]) / n)

    def test_an_unused_marker_is_not_a_bonus(self):
        book = Bill(3)
        for a in range(3):
            book.observe(a, 0.7, 0.95, (), 0.5)
        self.assertIsNone(book.split()[1])

    def test_sensory_challenge_uses_actual_pre_payment_prediction(self):
        agent = ContextAgent(2, 2, 1, 7)
        x = (0, 0.5)
        for t in range(24):
            action = agent.step(x)
            predicted = agent.last_decision.ordinary.forecast[action]
            paid = (action + 1) / 3
            x = (0, paid)
            agent.learn(x)
            self.assertEqual(agent.trail[-1][3], predicted)
        book = agent.trips[(0,)].bills["now"]
        no = book.shared.rate(0)
        h = book.personal.strength
        ratio = paid * math.log(predicted / no) + (1 - paid) * math.log((1 - predicted) / (1 - no))
        before = book.sensory
        agent.step(x)
        self.assertAlmostEqual(book.sensory - before, ratio / h)

    def test_only_pledged_checks_borrow_other_ages(self):
        bill = Bill(3)
        key = (1, 0)
        for _ in range(10):
            bill.observe(0, 0.10, 0.95, (), 0.5)
            bill.observe(0, 0.90, 0.95, (key,), 0.5)
            bill.observe(1, 0.70, 0.95, (), 0.5)
        offer = bill.quote("now", key, False, 1, 0.04, 0.5)
        self.assertLess(offer.pooled[0], offer.peer[0])
        self.assertGreater(offer.check[0], 0.0)
        self.assertEqual(offer.allowance[0], offer.age[0])
        self.assertEqual(offer.allowance[1], 0.0)
        self.assertLess(offer.allowance[2], offer.age[2])
        self.assertEqual(replace(offer, check=(0.0,) * 3).allowance, offer.age)
        self.assertEqual(replace(offer, age=(0.4, 0.0, 0.0)).allowance, (0.4, 0.0, 0.0))
        self.assertIn("pooled", offer.explain())

    def test_squared_check_charge_does_not_spend_a_real_bill(self):
        bill = Bill(4)
        key = (1,)
        bill.observe(1, 0.1, 0.95, (key,), 0.5)
        original = bill.quote("tail", key, True, 3.0, 0.04, 0.5)
        age = (0.6, 0.3, 0.4, 0.0)
        offer = replace(original, age=age, check=(0.3, 0.0, 0.0, 0.0), stale=(0.0,) * 4)
        self.assertEqual(offer.age, age)
        self.assertEqual(offer.local, original.local)
        self.assertEqual(offer.stationary, original.stationary)
        self.assertEqual(offer.allowance[0], age[0])
        self.assertAlmostEqual(offer.allowance[1], 0.24)
        self.assertAlmostEqual(offer.allowance[2], 0.32)
        self.assertEqual(replace(offer, check=(0.8, 0.0, 0.0, 0.0)).allowance, (0.6, 0.0, 0.0, 0.0))
        for k, score in enumerate(offer.scores):
            self.assertAlmostEqual(score, offer.local[k] + math.hypot(offer.allowance[k], offer.check[k]))
