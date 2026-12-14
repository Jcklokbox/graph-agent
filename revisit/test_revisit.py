"""Contract tests use rehearsal tapes only. They are not qualification results."""

import ast
import json
import math
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from statistics import fmean

from development.research.revisit_agent import RevisitAgent, Row
from revisit.lives import TASKS, play, tape
from revisit.report import estimate
from revisit.scoring import pack, score, unpack
from revisit.track import BOOKS, ROOT, TESTS, block, factory


class AgentTest(unittest.TestCase):
    def test_decisions_are_pre_feedback_and_paid_once(self):
        who = RevisitAgent(3, 141)
        x = (1, 0, 1, 0.5)
        with self.assertRaises(RuntimeError):
            who.learn((1, 1, 1, 0))
        action = who.step(x)
        record = who.last_decision
        before = record.explain()
        with self.assertRaises(RuntimeError):
            who.step(x)
        with self.assertRaises(ValueError):
            who.learn((1, 1, 1, 0.5))
        who.learn((1, 1, 1, 1))
        self.assertEqual(who.events, 1)
        self.assertEqual(record.explain(), before)
        with self.assertRaises(FrozenInstanceError):
            record.action = 1 - action
        self.assertEqual(who.places[x[:3]].previous, (action, 1))
        for row in who.views.rows:
            self.assertEqual(row.wins[action], 1)
            self.assertEqual(row.count[1 - action], 0)
        with self.assertRaises(RuntimeError):
            who.learn((1, 1, 1, 1))

    def test_unrelated_work_does_not_age_a_conditional_trial(self):
        actor = RevisitAgent(3)
        f = (1, 1, 1)
        other = (0, 0, 0)
        a = actor.step((*f, 0.5))
        actor.learn((*f, 1))
        b = actor.step((*f, 1))
        actor.learn((*other, 0))
        row = actor.places[f].returns[0].row(a, 1)
        self.assertEqual(row.count[b], 1)
        for t in range(10):
            actor.step((*other, t % 2))
            actor.learn((*other, (t + 1) % 2))
        self.assertEqual(row.missed[1 - b], 1)
        self.assertEqual(row.count[b], 1)

    def test_neglect_is_not_evidence_of_a_reward(self):
        row = Row()
        row.visit(1, 0, 0.95)
        low = row.rate(1)
        for _ in range(40):
            row.visit(0, 1, 0.95)
        self.assertEqual(row.wins[1], 0)
        self.assertGreater(row.rate(1), low)
        self.assertLess(row.rate(1), 0.5)
        self.assertAlmostEqual(row.count[1], 0.95**40)
        self.assertEqual(row.missed, [0, 40])

    def test_explanation_reconstructs_choice(self):
        flipped = []

        def record(t, who, a):
            d = who.last_decision
            if abs(d.margin) > 1e-12:
                self.assertEqual(a, int(d.margin > 0))
            self.assertAlmostEqual(d.ordinary + d.recall + d.carry, 1.0)
            if d.recheck:
                self.assertNotEqual(a, int(d.before_revisit > 0))
                flipped.append(t)

        play(tape("practice", 0, "plain"), factory("revisit"), True, observe=record)
        self.assertTrue(flipped)

    def test_policy_has_no_evaluator_imports(self):
        tree = ast.parse((ROOT / "development/research/revisit_agent.py").read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(i.name for i in node.names)
            if isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        self.assertLessEqual(imported, {"math", "random", "itertools", "dataclasses"})


class PaymentTest(unittest.TestCase):
    def test_half_and_whole_accounting(self):
        for family in TASKS:
            game = tape("practice", 13, family)
            h = play(game, factory("revisit"), False)
            c = play(game, factory("revisit"), True)
            data = pack(h + c)
            self.assertEqual(unpack(data, len(game.offers)), h + c)
            stats = score(game, data)
            self.assertAlmostEqual(stats["earned"], 100 * fmean(int(y) for y in h[1] + c[1]))
            for branch in ("changed", "steady"):
                self.assertAlmostEqual(
                    stats[branch],
                    stats["setup"] + (1 - game.cut / len(game.offers)) * stats["post_" + branch],
                )

    def test_only_the_off_path_choice_can_improve(self):
        for family in TASKS:
            game = tape("practice", 7, family)
            for o in game.offers:
                for previous in (None, 0, 1):
                    old = o.habit(previous)
                    before, after = o.rates(previous, False), o.rates(previous, True)
                    self.assertEqual(before[old], after[old])
                    self.assertGreaterEqual(after[1 - old], before[1 - old])
                    if o.toll is not None:
                        self.assertGreater((o.base + o.other) / 2, max(o.other, o.toll))

    def test_twin_prefix_mandatory_even_if_early_action_got_same_reward(self):
        game = tape("practice", 22, "plain")
        a0, y0 = play(game, factory("bonus"), False)
        a1, y1 = play(game, factory("bonus"), True)
        changed = str(1 - int(a1[0])) + a1[1:]
        with self.assertRaisesRegex(ValueError, "diverged"):
            score(game, pack((a0, y0, changed, y1)))
        with self.assertRaisesRegex(ValueError, "Outcome"):
            score(game, pack((a0, str(1 - int(y0[0])) + y0[1:], a1, y1)))

    def test_no_markers_and_no_false_probe(self):
        game = tape("practice", 5, "plain")
        main = game.offers[0].main

        class Fixed:
            def __init__(self, seed):
                self.seen = 0

            def step(self, x):
                self.seen += 1
                if len(x) != 4 or x[-1] not in (0, 1, 0.5):
                    raise AssertionError("Unexpected observation")
                return main

            def learn(self, y):
                if len(y) != 4 or y[-1] not in (0, 1):
                    raise AssertionError("Unexpected reward")

        a = play(game, Fixed, False)
        b = play(game, Fixed, True)
        self.assertEqual(a, b)
        metrics = score(game, pack(a + b))
        self.assertEqual(metrics["delay"], len(game.offers) - game.cut)
        self.assertEqual(metrics["use"], 0)
        self.assertEqual(metrics["hold"], 100)
        self.assertEqual(metrics["on_time"], 0)

    def test_no_cut_is_exposed(self):
        game = tape("practice", 9, "flicker")
        other = replace(game, cut=1)
        for name in (*BOOKS, "revisit", *TESTS):
            self.assertEqual(play(game, factory(name), False), play(other, factory(name), False))

    def test_resume_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            args = folder, "discount", "practice", 0
            fresh, out = block(*args, create=True)
            self.assertTrue(fresh)
            self.assertEqual(block(*args, create=True), (False, out))
            item = next(folder.iterdir())
            data = json.loads(item.read_bytes())
            data["pairs"][0] = "00"
            item.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "checksum"):
                block(*args)
            with self.assertRaises(FileNotFoundError):
                block(folder, "pick", "practice", 0)

    def test_variance_is_across_bundles_not_actions(self):
        result = estimate({"a": [1, 3], "b": [0, 4]})
        self.assertEqual(result["mean"], 2.0)
        self.assertAlmostEqual(result["se"], math.sqrt(5) / 2)


if __name__ == "__main__":
    unittest.main()
