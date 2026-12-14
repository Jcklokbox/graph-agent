"""Protocol invariants, not another empirical cohort."""

import ast
import copy
import tempfile
import unittest
from pathlib import Path

from field_panel.controls import Coin
from field_panel.metrics import decisions, holm, sign_test
from field_panel.report import check_lock, inspect
from field_panel.run import FROZEN, guard_counts, old_hash, write_once
from field_panel.worlds import CUT, HORIZON, TASKS, Tape, bundle, play


class BlackBox:
    def __init__(self):
        self.x = None
        self.n = 0

    def step(self, x):
        assert len(x) == 4 and x[-1] in (0, 1, 0.5)
        assert all(t in (0, 1) for t in x[:3])
        assert (self.n == 0 and x[-1] == 0.5) or x == self.x
        self.x = None
        return self.n % 2

    def learn(self, y):
        assert self.x is None and y[-1] in (0, 1)
        self.n += 1
        self.x = y


class TestField(unittest.TestCase):
    def test_exact_input_and_budget(self):
        for task in TASKS:
            tape = Tape("protocol-unit", 0, task)
            for k in tape.branches:
                actor = BlackBox()
                row = play(tape, k, actor, "qa")
                self.assertEqual(actor.n, HORIZON)
                self.assertEqual(len(row["rewards"]), HORIZON)
                self.assertEqual(
                    row["total"], {"gap": 16, "route": 16, "resource": 32}.get(task, HORIZON - tape.cut)
                )

    def test_prefix_and_payoff_replay(self):
        rows = bundle("protocol-unit", 0, "coin", Coin)
        self.assertEqual(len(inspect(rows, "protocol-unit", 0, "coin")), 15)
        self.assertRaises(ValueError, inspect, rows[:-1] + rows[:1], "protocol-unit", 0, "coin")
        altered = copy.deepcopy(rows)
        r = altered[-1]
        r["rewards"] = r["rewards"][:-1] + str(1 - int(r["rewards"][-1]))
        self.assertRaises(ValueError, inspect, altered, "protocol-unit", 0, "coin")
        rows[-1]["hit"] += 1
        self.assertRaises(ValueError, inspect, rows, "protocol-unit", 0, "coin")

    def test_transfer_is_novel_and_not_leaked(self):
        tape = Tape("protocol-unit", 0, "cue")
        frames = [x.frame for x in tape.stream("live")]
        self.assertTrue(set(frames[: CUT["cue"]]).isdisjoint(frames[CUT["cue"] :]))
        self.assertEqual(frames, [x.frame for x in tape.stream("null")])
        gap = Tape("protocol-unit", 0, "gap")
        frames = [x.frame for x in gap.stream("live")]
        self.assertEqual(len(set(frames[82::3])), 1)
        self.assertEqual(frames, [x.frame for x in gap.stream("null")])

    def test_silent_change_is_unobservable_until_revisited(self):
        tape = Tape("protocol-unit", 3, "silent")
        for t, (x, y) in enumerate(zip(tape.stream("live"), tape.stream("null"), strict=True)):
            self.assertEqual(x.frame, y.frame)
            self.assertEqual(x.rates[tape.a], y.rates[tape.a])
            self.assertEqual(x.rates[1 - tape.a] != y.rates[1 - tape.a], t >= tape.cut)

    def test_action_changes_arrival_not_immediate_reward(self):
        tape = Tape("protocol-unit", 5, "route")
        good, bad = tape.stream("live"), tape.stream("live")
        for j in range(56):
            x, y = next(good), next(bad)
            self.assertEqual(x, y)
            self.assertEqual(x.rates, (0.5, 0.5))
            x, y = good.send(tape.a), bad.send(1 - tape.a)
            if j >= 40:
                self.assertEqual(x, y)
                x, y = good.send(0), bad.send(1)
            self.assertNotEqual(x.frame, y.frame)
            self.assertEqual(x.rates, (0.85, 0.85))
            self.assertEqual(y.rates, (0.15, 0.15))

    def test_resource_exhaustion_depends_on_local_actions(self):
        tape = Tape("protocol-unit", 7, "resource")
        for branch in tape.branches:
            line = tape.stream(branch)
            current = next(line)
            for j in range(96):
                if j >= 64:
                    self.assertIsNone(current.preferred)
                    current = line.send(1 - tape.a)
                p = 0.70 if branch == "null" and j >= 64 else 0.95 if j == 0 else 0.45
                self.assertEqual(current.rates[tape.a], p)
                if j < 95:
                    current = line.send(tape.a)

    def test_sign_and_holm(self):
        self.assertEqual(sign_test([0, 0]), 1)
        self.assertEqual(sign_test([0, 1, 1, -1]), 0.5)
        self.assertEqual(sign_test([1] * 12), 1 / 4096)
        self.assertEqual(holm({"a": 0.01, "b": 0.11, "c": 0.13}), {"a": 0.03, "b": 0.22, "c": 0.22})

    def test_never_award_by_hit_rate_alone(self):
        rows = {
            k: {
                "a": 0.8,
                "b": 0.9,
                "n": 0.5 if k not in ("swap", "silent", "resource") else 0.8,
                "contrast": 0.2,
                "p": 0.001,
            }
            for k in TASKS
        }
        decisions(rows)
        self.assertTrue(all(r["passed"] for r in rows.values()))
        for task, field, bad in zip(
            TASKS,
            ("a", "b", "n", "contrast", "p", "n", "n"),
            (0.69, 0.69, 0.6, 0.14, 0.08, 0.61, 0.69),
            strict=True,
        ):
            rows[task][field] = bad
        decisions(rows)
        self.assertFalse(any(r["passed"] for r in rows.values()))

    def test_reuse_is_safe(self):
        check_lock()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "copy.json"
            write_once(p, {"a": 1})
            write_once(p, {"a": 1})
            self.assertRaises(ValueError, write_once, p, {"a": 2})
            self.assertNotEqual(old_hash(d), FROZEN)
        code = ast.parse("if x > 2: y = 0 if z < 1 else 2")
        self.assertEqual(guard_counts(code), (2, 1))


if __name__ == "__main__":
    unittest.main()
