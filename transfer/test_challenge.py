"""Semantic unit tests only; the challenge's candidate and notebook do not run here."""
from collections import Counter
from itertools import product
import json
import unittest

from transfer.challenge import (
    CELLS, FORK, PLANNING, SETTLE, WAIT, Challenge, _Trial, _World, _schedule,
)


def _case(area="brook", index=0):
    return Challenge(PLANNING["namespace"], area, index, "reservation", "standard")


class WorldTests(unittest.TestCase):
    def test_calendar_strata_and_matched_cost(self):
        for area, turns in (("brook", 1920), ("march", 2400)):
            first = Counter()
            for index in PLANNING["calendars"]:
                case = _case(area, index)
                rows, cutoff = _schedule(area, index)
                self.assertEqual((len(rows), case._turns), (480, turns))
                self.assertEqual(sum(t.deferred for t in rows), 240)
                self.assertIn(cutoff, (352, 368, 384, 400))
                self.assertTrue(all(t.target == t.echo for t in rows[:cutoff] if t.deferred))
                self.assertTrue(rows[cutoff].deferred)
                first[rows[cutoff].target, rows[cutoff].echo] += 1
                for group in ("tail_direct", "cold_deferred", "late_deferred"):
                    if group == "tail_direct":
                        subset = [t for t in rows[cutoff - 64:cutoff] if not t.deferred]
                        expected = 8
                    else:
                        joint = [t for t in rows[cutoff:] if t.deferred]
                        subset = joint[:16] if group == "cold_deferred" else joint[-16:]
                        expected = 4
                    self.assertEqual(Counter((t.target, t.echo) for t in subset),
                                     Counter({c: expected for c in CELLS}))
                self.assertEqual(_schedule(area, index), (rows, cutoff))
            self.assertEqual(first, Counter({c: 4 for c in CELLS}))

    def test_every_fork_and_settlement_command_against_one_round_oracle(self):
        for (target, echo), deferred, gap, fork_action, settle_action in product(
            CELLS, (0, 1), (1, 2), range(3), range(3)
        ):
            world = _World((_Trial(target, echo, deferred, (echo,) * gap),))
            self.assertEqual(world.start(), (0, 0, 0, target, 0, 0.50))
            for passive in range(1 + gap):
                x = world.step(passive % 3)
                self.assertEqual(x[-1], 0.50)
            self.assertEqual(world.stage, FORK)
            self.assertEqual(x, (1, 0, deferred, echo, 0, 0.50))
            finish = world.step(fork_action)
            self.assertEqual(world.stage, SETTLE)
            purchased_right_side = deferred and fork_action == target
            self.assertEqual(finish[:-1],
                             (1, 1, deferred, target if purchased_right_side else 0, int(purchased_right_side)))
            expected_fork = (
                0.50 if fork_action == WAIT
                else 0.35 if deferred
                else 0.85 if fork_action == target
                else 0.15
            )
            collected = purchased_right_side and settle_action == fork_action
            expected_settle = 1.00 if collected else 0.45 if deferred and settle_action != WAIT else 0.50
            self.assertEqual(finish[-1], expected_fork)
            self.assertEqual(world.step(settle_action)[-1], expected_settle)
            self.assertEqual(world.outcomes[0].collected, bool(collected))
            self.assertEqual(world.outcomes[0].gain_ticks, round(100 * (expected_fork + expected_settle - 1)))

    def test_fork_does_not_reveal_past_source(self):
        a = _World((_Trial(0, 1, 1, (1, 1)),))
        b = _World((_Trial(1, 1, 1, (1, 1)),))
        self.assertNotEqual(a.start(), b.start())
        for _ in range(3):
            self.assertEqual(a.step(WAIT), b.step(WAIT))
        self.assertNotEqual(a.step(0), b.step(0))
        self.assertEqual(a.step(0)[-1], 1.00)
        self.assertEqual(b.step(0)[-1], 0.45)

    def test_counterfactual_tape_changes_cost_and_claim(self):
        case = _case()
        actions = [WAIT] * case._turns
        payments = [0.50] * case._turns
        row_index = next(i for i, t in enumerate(case._trials) if t.deferred)
        row = case._trials[row_index]
        fork = 4 * row_index + 2
        actions[fork:fork + 2] = [row.target, row.target]
        payments[fork:fork + 2] = [0.35, 1.00]
        good = case.external("unused", None, saved=dict(actions=actions, payments=payments))
        self.assertEqual(good["tapes"]["payments"][fork + 1], 1.00)
        actions[fork] = 1 - row.target
        with self.assertRaisesRegex(ValueError, f"turn {fork + 1}"):
            case.external("unused", None, saved=dict(actions=actions, payments=payments))
        payments[fork + 1] = 0.45
        bad = case.external("unused", None, saved=dict(actions=actions, payments=payments))
        self.assertEqual(bad["tapes"]["payments"][fork + 1], 0.45)

    def test_external_and_json_replay(self):
        class WaitActor:
            def __init__(self, n_inputs, n_actions, value_index, seed):
                self.expected = None
                assert (n_inputs, n_actions, value_index) == (6, 3, 5)

            def step(self, x):
                assert len(x) == 6
                assert x == self.expected or (self.expected is None and x[5] == 0.50)
                self.expected = None
                return WAIT

            def learn(self, y):
                assert self.expected is None
                self.expected = y

        case = _case("march", 9)
        out = case.external("wait", {"wait": WaitActor})
        self.assertEqual(set(out["score"]), {"turns", *PLANNING["fields"]})
        self.assertEqual(out["score"]["turns"], 2400)
        self.assertEqual(out["score"]["mean_payment"], 0.50)
        self.assertEqual(out["score"]["cold_gain"], 0.0)
        self.assertFalse(out["score"]["first_collected"])
        tape = json.loads(json.dumps(out["tapes"]))
        replay = case.external("no such actor", None, saved=tape)
        self.assertEqual(json.dumps(out, sort_keys=True), json.dumps(replay, sort_keys=True))
        for corrupt in (0.51, float("nan"), True, "0.50"):
            tape["payments"][0] = corrupt
            with self.assertRaisesRegex(ValueError, "payment tape mismatch at turn 0"):
                case.external("no such actor", None, saved=tape)


if __name__ == "__main__":
    unittest.main()
