"""Short executable contracts for actual choices as well as local arithmetic."""

import pickle
import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import product

import numpy as np
from graph_agent import Agent
from research.distinctions import Attempt, Estimate, Question, Region
from research.opportunity import Opportunity, compare, leaders, means, returns
from research.signal_agent import MotionEvidence
from research.tie_agent import MotionAgent, SecondaryPlan, SignalTieAgent, TieAgent


def scripted_return(counts, path, visits, policy):
    """Independent check: enumerate fixed answer trees, not a Bellman recursion."""
    if visits == 0:
        return Fraction(0)
    action = policy[path]
    n = sum(counts[action])
    result = Fraction(0)
    for won in (0, 1):
        probability = Fraction(2 * counts[action][won] + 1, 2 * n + 2)
        updated = [list(row) for row in counts]
        updated[action][won] += 1
        future = scripted_return(updated, 2 * path + 1 + won, visits - 1, policy)
        result += probability * (won + future)
    return result


class OpportunityTests(unittest.TestCase):
    def test_exact_value_of_best_contingent_policy(self):
        for counts in (((0, 0), (0, 0)), ((1, 2), (0, 0)), ((0, 2), (2, 1))):
            for visits in (1, 2, 3):
                for a, score in enumerate(returns(counts, visits)):
                    best = max(
                        scripted_return(counts, 0, visits, (a, *policy))
                        for policy in product((0, 1), repeat=2**visits - 2)
                    )
                    self.assertAlmostEqual(score, float(best))

    def test_symmetry_and_value_bounds(self):
        for l, w, m, n in product(range(3), repeat=4):
            counts = ((l, w), (m, n))
            scores = returns(counts, 6)
            self.assertEqual(
                leaders(scores), tuple(i for i in (0, 1) if 1 - i in leaders(returns(counts[::-1], 6)))
            )
            for score, p in zip(scores, means(counts)):
                self.assertGreaterEqual(score + 1e-10, p + 5 * max(means(counts)))
                self.assertLessEqual(score, p + 5 + 1e-10)
            np.testing.assert_allclose(scores, returns(counts[::-1], 6)[::-1])

    def test_pays_when_an_answer_can_change_a_later_choice_then_stops(self):
        # Seed 1 starts with action 0. No forced training history.
        agent = Opportunity(1, 1, dated=False)
        for reward in (1, 1, 0):
            self.assertEqual(agent.step((0, 0.5)), 0)
            agent.learn((0, reward))
        before = tuple(agent.history)
        self.assertEqual(agent.step((0, 0)), 1)
        decision = agent.last_decision
        self.assertEqual(tuple(agent.history), before)
        self.assertEqual(decision.offer.counts, ((1, 2), (0, 0)))
        self.assertGreater(decision.offer.cost(1), 0)
        self.assertEqual(leaders(decision.offer.now), (0,))
        self.assertEqual(decision.offer.replies(1), ((0,), (1,)))
        report = decision.explain()
        agent.learn((0, 0))
        self.assertEqual(agent.history[-1], Attempt((0,), 1, 0, (0,)))
        self.assertEqual(len(agent.history), 4)
        self.assertEqual(decision.explain(), report)
        self.assertEqual(agent.step((0, 0)), 0)
        self.assertEqual(agent.last_decision.offer.cost(0), 0)

    def test_respects_path_and_current_time_cut_not_old_or_irrelevant_rows(self):
        old = Estimate(((10, 0), (0, 10)), True)
        current = Estimate(((1, 2), (0, 0)), False)
        tree = Question(0, 1, (Region(0, old), Region(0, current, 20, old)))
        offer = compare(tree, (0, 1, 0), 6)
        self.assertEqual(offer.conditions, ((1, 1),))
        self.assertEqual((offer.since, offer.counts), (20, current.counts))
        self.assertEqual(offer.ties, (1,))
        self.assertEqual(compare(tree, (0, 1, 0), 1).ties, (0,))
        self.assertEqual(compare(tree, (0, 1, 0), 1).replies(0), ())

    def test_invalid_budget(self):
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                Opportunity(2, 73, visits=bad)


class TieAgentTests(unittest.TestCase):
    def test_pure_query_and_exactly_one_observed_choice(self):
        agent = TieAgent(4, seed=3)
        x = [0, 0, 1, 0, 0.5]
        before = pickle.dumps(agent)
        queried = agent.plan(x, np.zeros((5, 8)))
        self.assertIsInstance(queried, SecondaryPlan)
        self.assertEqual(pickle.dumps(agent), before)
        with self.assertRaises(RuntimeError):
            agent.learn(x)
        action = agent.step(x)
        decision = agent.last_decision
        self.assertEqual(decision.plan, queried)
        self.assertEqual(decision.plan.primary.ties, (0, 1))
        self.assertEqual(decision.action, action)
        self.assertIn("exact tie", decision.explain())
        with self.assertRaises(FrozenInstanceError):
            decision.plan.offer.since = 3
        with self.assertRaises(RuntimeError):
            agent.step(x)
        with self.assertRaises(ValueError):
            agent.learn(x)  # Reward is not yet binary.
        self.assertEqual(agent.factor.t, 0)
        self.assertEqual(agent.history, [])
        x[0] = 1  # Mutating the caller's list cannot edit the origin.
        agent.learn([0, 1, 1, 0, 1])
        self.assertIs(agent.last_decision, decision)
        self.assertEqual(agent.history, [Attempt((0, 0, 1, 0), action, 1, (0, 1, 1, 0))])
        self.assertEqual(agent.reward.replay[-1].action, action)
        self.assertEqual(agent.reward.total, 1)
        self.assertEqual(agent.factor.t, 1)

    def test_strict_primary_plans_survive_and_both_memories_follow_emitted_actions(self):
        actor = TieAgent(4, seed=19)
        reference = Agent(5, 2, 4, seed=19)
        x = (0, 0, 0, 0, 0.5)
        ties = strict = 0
        for t in range(32):
            # Replay *the emitted action* through a separate unmodified primary.
            # A persistent control effect makes some primary scores strictly different.
            rng = pickle.loads(pickle.dumps(actor.rng))
            forecast = reference.plan(x, rng.random((actor.draws, actor.factor.J + 4)))
            a = actor.step(x)
            plan = actor.last_decision.plan
            if len(forecast.ties) == 1:
                strict += 1
                self.assertEqual(plan, forecast)
                self.assertEqual(a, forecast.ties[0])
            else:
                ties += 1
                self.assertEqual(plan.primary, forecast)
            y = (a, 0, 0, 0, a if t >= 4 else 0)
            reference.factor.predict(x, a)
            reference.factor.learn(x, a, y)
            actor.learn(y)
            self.assertEqual(actor.history[-1].action, a)
            self.assertEqual(actor.reward.replay[-1].action, a)
            self.assertEqual(len(actor.history), t + 1)
            x = y
        self.assertGreater(ties, 0)
        self.assertGreater(strict, 0)

    def test_signal_resolver_is_pure_and_accounts_for_strict_choices_too(self):
        agent = SignalTieAgent(2, 39)
        x = (0, 0, 0.5)
        before = pickle.dumps(agent)
        first = agent.plan(x, np.zeros((5, 6)))
        repeat = agent.plan(x, np.ones((5, 6)))
        self.assertEqual(pickle.dumps(agent), before)
        self.assertEqual(first.offer, repeat.offer)
        ties = 0
        for t in range(32):
            a = agent.step(x)
            decision = agent.last_decision
            if isinstance(decision.plan, SecondaryPlan):
                ties += 1
                self.assertEqual(decision.plan.primary.ties, (0, 1))
                self.assertIn("previous action/reward", decision.explain())
            elif len(decision.ties) != 1:
                self.fail("Only strict choices bypass the experimental plan")
            reward = int(t >= 4 and a == 1)
            y = (a, 0, reward)
            agent.learn(y)
            self.assertEqual(agent.signal.previous, (a, reward))
            self.assertEqual(agent.signal.events, t + 1)
            self.assertEqual(agent.factor.t, t + 1)
            self.assertEqual(agent.reward.replay[-1].action, a)
            self.assertIs(decision, agent.last_decision)
            x = y
        self.assertGreater(ties, 0)
        self.assertLess(ties, 32)


class MotionTests(unittest.TestCase):
    def test_motion_needs_contrast_at_the_same_origin(self):
        predicted, fixed, confounded = (MotionEvidence(2) for _ in range(3))
        for i in range(20):
            a = i % 2
            predicted.learn((0, 0), a, (a, 0))
            fixed.learn((0, 0), a, (0, 0))
            confounded.learn((a, 0), a, (a, 0))
        self.assertGreater(predicted.log_ratio, 3)
        self.assertLess(fixed.log_ratio, 0)
        self.assertEqual(confounded.log_ratio, 0)

    def test_control_switches_plans_without_discarding_the_actual_history(self):
        agent = MotionAgent(2, 0)
        x = (0, 0, 0.5)
        first = agent.step(x)
        record = agent.last_decision
        self.assertIsInstance(record.plan, SecondaryPlan)
        self.assertEqual(record.log_control, 0)
        agent.learn((first, 1, 0))
        agent.step((first, 1, 0))
        x = (0, 0, 0)
        agent.learn(x)
        for _ in range(24):
            a = agent.step(x)
            y = (a, 1, 0)
            agent.learn(y)
            agent.step(y)
            agent.learn(x)
        before = pickle.dumps(agent)
        plan = agent.plan(x, np.zeros((5, 6)))
        self.assertEqual(pickle.dumps(agent), before)
        self.assertNotIsInstance(plan, SecondaryPlan)
        a = agent.step(x)
        self.assertIn("Primary selected", agent.last_decision.explain())
        agent.learn((a, 1, 1))
        self.assertEqual(agent.signal.previous, (a, 1))
        self.assertEqual(agent.signal.events, 51)
        self.assertEqual(agent.factor.t, 51)
        self.assertIn("0.0000 vs", record.explain())

    def test_motion_can_be_local_to_the_choice_at_hand(self):
        agent = MotionAgent(2, 1, local=True)
        for i in range(24):
            a = i % 2
            agent.motion.learn((0, 0), a, (a, 1))
            agent.motion.learn((1, 0), a, (0, 1))
        self.assertGreater(agent.motion.log_ratio, 3)
        self.assertGreater(agent._control((0, 0)), 3)
        self.assertLess(agent._control((1, 0)), 0)
        self.assertAlmostEqual(sum(agent.motion.by_origin.values()), agent.motion.log_ratio)
        self.assertEqual(agent._control((1, 1)), 0)
        self.assertNotIn((1, 1), agent.motion.by_origin)
        uniform = np.zeros((5, 6))
        self.assertNotIsInstance(agent.plan((0, 0, 0), uniform), SecondaryPlan)
        self.assertIsInstance(agent.plan((1, 0, 0), uniform), SecondaryPlan)
