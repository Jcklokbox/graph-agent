"""Exercise the public entry point and the reasons returned by the real policy.

These are regression and interpretation checks, not a new experiment.
"""

import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

import agents
import numpy as np
from envs.tasks import SPLITS, VARIANTS
from eval import benchmark
from graph_agent import Agent
from graph_agent.__main__ import example

SOURCE = Path(__file__).resolve().parents[1]
ROOT = SOURCE.parent
STRICT = os.environ.get("GRAPH_AGENT_BINARY_CHECK") == "1"


class PublicControllerTests(unittest.TestCase):
    def test_runtime_independent_of_research_and_legacy_modules(self):
        code = """
import sys
class Forbidden:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'agents', 'baselines', 'legacy', 'envs', 'eval', 'research', 'harness'}:
            raise AssertionError(name)
sys.meta_path.insert(0, Forbidden())
from graph_agent import Agent
agent = Agent(5, 2, 4)
x = [0., 0., 0., 0., .5]
a = agent.step(x)
agent.learn(x)
assert agent.last_decision.action == a
"""
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_development_entry_point_dispatches_to_the_same_controller(self):
        for name in ("current", "v60"):
            self.assertIs(agents.agent_class(agents.load(name)), Agent)
        self.assertIsNot(agents.agent_class(agents.load("v12")), Agent)
        tiny = replace(VARIANTS["canc"], steps=4)

        # Keep the real environment, controller, and runner. Bound the work to
        # one exposed four-step development prefix in this process.
        def serial(fn, jobs):
            return [fn(*job) for job in jobs]

        with (
            patch.dict(benchmark.VARIANTS, {"canc": tiny}),
            patch.object(benchmark, "pmap", serial),
            patch.object(agents, "load", wraps=agents.load) as load,
        ):
            rows = benchmark.run("dev", ["canc"], verbose=False, n_seeds=1)
        self.assertEqual([call.args for call in load.call_args_list], [("current",), ("current",)])
        self.assertEqual(len(rows["canc"]["raw"]), 1)

    def test_active_checkout_cannot_impersonate_the_frozen_oracle(self):
        from eval.scripts.ar7_d65_parity import frozen_factor

        with self.assertRaisesRegex(RuntimeError, "requires the frozen development tree"):
            frozen_factor(6, 3, 5)

    def test_lifecycle_and_query_purity(self):
        agent = Agent(6, 3, 5, seed=7)
        x = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.5])
        with self.assertRaises(RuntimeError):
            agent.learn(x)
        before = pickle.dumps(agent)
        probe = agent.plan(x, np.zeros((5, 9)))
        self.assertEqual(pickle.dumps(agent), before)
        self.assertEqual(probe.ties, (0, 1, 2))
        a = agent.step(x)
        with self.assertRaises(RuntimeError):
            agent.step(x)
        record = agent.last_decision
        self.assertEqual(a, record.action)
        self.assertEqual(record.plan, probe)
        self.assertIn("seeded choice", record.explain())
        before = pickle.dumps(agent)
        agent.plan(x, np.ones((5, 9)))
        self.assertEqual(pickle.dumps(agent), before)
        agent.learn(x)
        self.assertIs(agent.last_decision, record)
        self.assertEqual(agent.reward.total, 1)
        self.assertEqual(agent.factor.t, 1)
        with self.assertRaises(FrozenInstanceError):
            record.plan.alternatives[0].score = 999
        agent.step(x)
        agent.learn(x)
        self.assertEqual(record.plan, probe)
        self.assertEqual(agent.reward.total, 2)


class DecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = {}
        for seed in (7, 29):
            agent = Agent(6, 3, 5, seed=seed)
            cls.episodes[seed] = [decision for _, decision, _ in example(agent, 96)]

    def test_specification_vectors(self):
        # The exact action strings and hash values live only in the mathematical spec.
        if SOURCE.name != "development" and not (ROOT / "docs/ALGORITHM.md").is_file():
            self.skipTest("Source-only benchmark snapshots omit the external specification")
        spec = (ROOT / "docs/ALGORITHM.md").read_text().split("### 9.1", 1)[1]
        vectors = re.findall(r"seed (\d+)\n([0-2]{96})\n([0-9a-f]{64})", spec)
        self.assertEqual([seed for seed, *_ in vectors], ["7", "29"])
        for seed, actions, digest in vectors:
            decisions = self.episodes[int(seed)]
            self.assertEqual("".join(str(d.action) for d in decisions), actions)
            scores = np.asarray([d.scores for d in decisions], dtype="<f8")
            self.assertEqual(tuple(scores[0]), (1.0, 1.0, 1.0))
            last = re.search(rf"seed {seed} +((?:0x.*))", spec).group(1).split()
            np.testing.assert_allclose(scores[-1], [float.fromhex(x) for x in last], atol=2e-14, rtol=0)
            if STRICT:
                self.assertEqual(hashlib.sha256(scores.tobytes()).hexdigest(), digest)

    def test_first_action_pull_reverses_the_preference(self):
        decision = self.episodes[7][37]
        self.assertEqual(decision.action, 2)
        self.assertEqual(decision.plan.projection, "exact")
        _, other, winner = decision.plan.alternatives
        self.assertLess(winner.immediate, other.immediate)
        self.assertLess(winner.continuation, other.continuation)
        self.assertLess(winner.without_pull, other.without_pull)
        self.assertGreater(winner.pull - other.pull, other.before_pull - winner.before_pull)
        self.assertAlmostEqual(winner.score - other.score, 0.0102121, places=7)
        self.assertIn("lead goes to 1", decision.explain())
        self.assertIn("unary(cue=3, lag=0)", decision.explain())

    def test_reconstruct_scores_and_pull_from_the_retained_arrivals(self):
        # No model state here: all these snapshots survive the end of learning.
        nonzero_option = False
        for decisions in self.episodes.values():
            for d in decisions:
                self.assertIn(d.action, d.ties)
                offers = np.asarray([a.offer for a in d.plan.arrivals])
                means = np.asarray([a.mean for a in d.plan.arrivals])
                witnessed = np.asarray([a.observations > 0 for a in d.plan.arrivals])
                for a in d.plan.alternatives:
                    reach = np.asarray(a.arrival_probabilities)
                    joint = offers + a.continuation_by_arrival
                    self.assertAlmostEqual(reach.sum(), 1.0)
                    self.assertAlmostEqual(reach @ offers, a.immediate)
                    self.assertAlmostEqual(reach @ a.continuation_by_arrival, a.continuation)
                    self.assertAlmostEqual(reach @ joint, a.before_pull)
                    peak = joint[witnessed].max() if witnessed.any() else joint.max()
                    pull = (peak - a.before_pull) / (2 + a.trials_from_origin)
                    self.assertAlmostEqual(pull, a.pull)
                    self.assertEqual(a.optimistic, a.before_pull + a.pull)
                    if a.fixed is None:
                        self.assertEqual(a.score, a.optimistic)
                        continue
                    self.assertAlmostEqual(reach @ (means + a.fixed_by_arrival), a.fixed)
                    self.assertEqual(a.score, max(a.optimistic, a.fixed + a.option))
                    if a.option > 1e-8:
                        self.assertNotEqual(a.score, a.optimistic + a.option)
                        nonzero_option = True
        self.assertTrue(nonzero_option)

    def test_command_reports_the_real_decision(self):
        result = subprocess.check_output([sys.executable, "-m", "graph_agent", "--json"], text=True)
        record = json.loads(result)
        decision = self.episodes[7][37]
        self.assertEqual((record["seed"], record["step"], record["action"]), (7, 37, 2))
        self.assertEqual(record["scores"], list(decision.scores))
        self.assertEqual(record["ties"], list(decision.ties))
        self.assertEqual(record["outcome"][-1], 0.45)


class ReachableMechanismTests(unittest.TestCase):
    def test_same_gap_different_bin_membership(self):
        """One known limitation, not an endorsement: changing bin placement matters."""

        def fifth_decision(payoff):
            agent = Agent(6, 2, 5, seed=1)
            x = np.asarray([0.0] * 5 + [0.5])
            for _ in range(4):
                a = agent.step(x)
                x = np.asarray([0.0] * 5 + [payoff[a]])
                agent.learn(x)
            agent.step(x)
            return agent.last_decision

        across = fifth_decision((0.49, 0.51))
        within = fifth_decision((0.51, 0.53))
        self.assertEqual(across.plan.action_visits, (2, 2))
        self.assertEqual(within.plan.action_visits, (2, 2))
        self.assertAlmostEqual(across.plan.split_log_evidence, np.log(6.0))
        self.assertLess(within.plan.split_log_evidence, 0)
        self.assertIn("Action split accepted", across.explain())
        self.assertIn("Action split rejected", within.explain())
        self.assertEqual(across.ties, (1,))
        self.assertEqual(within.ties, (0, 1))
        self.assertEqual(across.action, 1)
        for row in across.plan.alternatives:
            self.assertEqual(row.score, row.immediate + row.continuation)
            self.assertIsNone(row.fixed)
            self.assertEqual(row.pull, 0.0)

    def test_information_can_reverse_the_optimistic_ranking(self):
        # A two-position world with a blinking cue. 30% of the time the
        # reward depends on matching that cue. No manual state injection.
        rng = np.random.default_rng(19)
        agent = Agent(6, 2, 5, seed=0)
        x = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.5])
        for t in range(70):
            a = agent.step(x)
            reward = float(a == int(x[2])) if rng.random() < 0.3 else 0.5
            x = np.array([a == 0, a == 1, (t + 1) % 2, 0.0, 0.0, reward])
            agent.learn(x)
        decision = agent.last_decision
        winner, other = decision.plan.alternatives
        self.assertEqual(decision.action, 0)
        self.assertLess(winner.optimistic, other.optimistic)
        self.assertLess(winner.fixed, other.optimistic)
        self.assertEqual(winner.route, "fixed + information")
        self.assertEqual(winner.score, winner.fixed + winner.option)
        self.assertAlmostEqual(winner.option, 0.112249, places=6)
        self.assertIn("Without the information option, action 1 scores higher", decision.explain())

    def test_real_cues_progress_from_soft_to_joint_and_conditional_laws(self):
        _, _, env_seed, brain_seed = SPLITS["dev"]
        variant = VARIANTS["canc-noise3"]
        env = variant.make(env_seed + 15)
        agent = Agent(variant.n_inputs, variant.n_actions, 11, brain_seed + 15)
        obs = env.reset()
        first = {}
        for t in range(139):
            action = agent.step(obs)
            decision = agent.last_decision
            for arrival in decision.plan.arrivals:
                name = arrival.law.split("(")[0]
                first.setdefault(name, t)
                if name == "joint" and t == 89:
                    self.assertIn("cue=3, lag=0", arrival.law)
                    self.assertIn("moderator 7", arrival.law)
                    self.assertIn(arrival.law, decision.explain())
            obs = env.step(action)[0]
            agent.learn(obs)
        self.assertEqual(first["soft split"], 43)
        self.assertEqual(first["joint"], 89)
        self.assertEqual(first["conditional"], 138)

    def test_fixed_diagnostic_against_recorded_joint_intervention(self):
        """The independent fixed route historically reduced a contiguous copy."""
        from eval.scripts.ar6_adverse import build, run
        from eval.scripts.ar7_joint_fixture import compare

        v = VARIANTS["canc"]
        if SOURCE.name != "development" and not (SOURCE / "results/ar7/joint-fixture.json").is_file():
            self.skipTest("Source-only benchmark snapshots omit archived experiment results")
        result = run(v, 6, "opposite", build(v, 6, 4, 16, 5), 5, compare)
        all_cases = json.loads((SOURCE / "results/ar7/joint-fixture.json").read_text())
        expected = next(
            case["probes"]
            for case in all_cases
            if (case["variant"], case["seed"], case["arm"]) == ("canc", 6, "opposite")
        )
        for row, target in zip(result["results"], expected, strict=True):
            actual = dict(cancelled=row["cancelled"], **row["structure"])
            self.assertEqual(actual["selected"], target["selected"])
            self.assertEqual(actual["cancelled"], target["cancelled"])
            self.assertAlmostEqual(actual["delta"], target["delta"], places=13)
            if STRICT:
                self.assertEqual(actual, target)
