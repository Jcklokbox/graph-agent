"""Can a new outcome distinction reach an old choice without retraining that choice?"""

import unittest
from dataclasses import replace
from itertools import product

from research.distinctions import Attempt, fit
from research.routes import Routes, arrival_labels, destinations, learn_map, plan


def acquisition():
    """Balanced toy tape. A fork goes to an outcome; both outcomes initially pay."""
    tape = []
    for _ in range(10):
        for cue, extra, move, flicker in product((0, 1), repeat=4):
            fork = (1, cue, extra)
            food = (0, flicker, move ^ cue)
            tape.append(Attempt(fork, move, 0, food))
            tape.append(Attempt(food, 1 - move, 1, fork))
    return tape


def direct(bad):
    return [
        Attempt((0, cue, outcome), move, int(outcome != bad), (0, 1 - cue, 1 - outcome))
        for _ in range(12)
        for cue, outcome, move in product((0, 1), repeat=3)
    ]


def reward_tree(tape):
    return fit(tape, [e.reward for e in tape], 2)


class Revaluation(unittest.TestCase):
    def test_arrival_groups_are_local_to_each_refit_and_keep_every_visit(self):
        for tape in (acquisition(), acquisition() + direct(0), acquisition() + direct(1)):
            groups = tuple(destinations(reward_tree(tape)))
            for outcomes in (groups, groups[::-1]):
                expected = [
                    next(i for i, d in enumerate(outcomes) if d.includes(e.destination)) for e in tape
                ]
                self.assertEqual(arrival_labels(tape, outcomes), expected)
                self.assertEqual(arrival_labels([], outcomes), [])

    def test_destinations_are_learned_after_the_last_route(self):
        old = acquisition()
        old_model = reward_tree(old)
        self.assertEqual(len(tuple(destinations(old_model))), 2)
        for bad in (0, 1):
            tape = tuple(old + direct(bad))
            model = reward_tree(tape)
            self.assertEqual(len(tuple(destinations(model))), 3)
            for x in product((0, 1), repeat=3):
                groups = list(destinations(model))
                self.assertEqual(sum(d.includes(x) for d in groups), 1)
            for cue in (0, 1):
                start = (1, cue, 0)
                old_scores = plan(old, old_model, start).scores
                self.assertEqual(*old_scores)
                query = plan(tape, model, start)
                self.assertEqual(*query.now)
                self.assertGreater(query.scores[cue ^ bad ^ 1], query.scores[cue ^ bad])
                for a in (0, 1):
                    self.assertAlmostEqual(sum(query.arrival[a]), 1.0)
                    arrival = sum(p * d.value for p, d in zip(query.arrival[a], query.outcomes))
                    self.assertAlmostEqual(query.scores[a], arrival + query.now[a])
            self.assertEqual(tape, tuple(old + direct(bad)))

    def test_the_link_matters_not_just_changed_rewards(self):
        tape = acquisition() + direct(0)
        switched = [
            replace(e, destination=(*e.destination[:2], 1 - e.destination[2])) if e.origin[0] else e
            for e in tape
        ]
        self.assertEqual(reward_tree(tape), reward_tree(switched))
        first = plan(tape, reward_tree(tape), (1, 0, 0))
        second = plan(switched, reward_tree(switched), (1, 0, 0))
        self.assertEqual(first.now, second.now)
        self.assertEqual(first.outcomes, second.outcomes)
        self.assertEqual(first.scores, second.scores[::-1])
        self.assertGreater(first.scores[1], first.scores[0])

    def test_no_fictitious_observations_and_no_post_hoc_plan(self):
        agent = Routes(3, 5)
        agent.step((1, 0, 0, 0.5))
        self.assertEqual(agent.last_decision.scores, (1.0, 1.0))
        self.assertEqual(agent.history, [])
        self.assertEqual(agent.last_plan.arrival, ((1.0,), (1.0,)))
        before = agent.last_plan
        agent.learn((0, 1, 1, 1))
        self.assertIs(agent.last_plan, before)
        self.assertEqual(len(agent.history), 1)


class Refinement(unittest.TestCase):
    def test_longer_steps_group_by_both_reward_and_future_prospect(self):
        # Fork and waypoint pay nothing. A particular waypoint reaches the
        # better terminal on the next action. No waypoint label is supplied.
        history = []
        for _ in range(10):
            for q, a, b, c in product((0, 1), repeat=4):
                fork = (1, 0, q)
                waypoint = (0, 0, q ^ a)
                food = (0, 1, q ^ a)
                history.extend(
                    (
                        Attempt(fork, a, 0, waypoint),
                        Attempt(waypoint, b, 0, food),
                        Attempt(food, c, food[2], fork),
                    )
                )
        rewards = fit(history, [e.reward for e in history], 2, depth=3)
        graph = learn_map(history, rewards, depth=3, horizon=3)
        for q in (0, 1):
            start = (1, 0, q)
            self.assertAlmostEqual(*graph.shorter.at(start).scores)
            scores = graph.at(start).scores
            self.assertGreater(scores[1 - q], scores[q])
        for bits in product((0, 1), repeat=3):
            matches = [d for d in graph.outcomes if d.includes(bits)]
            self.assertEqual(len(matches), 1)
            self.assertAlmostEqual(matches[0].value, max(graph.shorter.at(bits).scores))
            self.assertEqual(len(dict(matches[0].conditions)), len(matches[0].conditions))

    def test_a_counterfactual_forecast_does_not_replace_a_real_choice(self):
        agent = Routes(3, 10, horizon=3)
        agent.step((0, 0, 1, 0.5))
        trace = agent.last_plan
        agent.learn((0, 1, 1, 0))
        agent.scores((1, 0, 0))
        self.assertIs(agent.last_plan, trace)
        self.assertEqual(agent.last_decision.scores, trace.scores)
        self.assertEqual(len(agent.history), 1)
        with self.assertRaises(ValueError):
            learn_map(agent.history, agent.model(), horizon=1)

    def test_support_comes_from_reached_not_merely_possible_destinations(self):
        # Reward depends on x[0]; the next reward group depends on x[1].
        # Their intersection has four regions, but only two occur as arrivals.
        history = [
            Attempt((i, j), a, i, (j, 0))
            for _ in range(10)
            for i, j in ((0, 0), (1, 0), (0, 1))
            for a in (0, 1)
        ]
        rewards = reward_tree(history)
        all_groups = learn_map(history, rewards, horizon=3)
        seen = learn_map(history, rewards, horizon=3, observed_only=True)
        self.assertEqual(len(all_groups.outcomes), 4)
        self.assertEqual(len(seen.outcomes), 2)
        for group in seen.outcomes:
            self.assertTrue(any(group.includes(e.destination) for e in history))
        for row in seen.at((1, 1)).arrival:
            self.assertAlmostEqual(sum(row), 1.0)
        empty = Routes(2, 0, horizon=3, observed_only=True)
        self.assertEqual(empty.scores((1, 0)), (1.5, 1.5))
