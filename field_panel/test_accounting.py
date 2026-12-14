"""Second, index-based check of recorded rewards and skill labels.

This does not use Tape.stream, play, or their scoring flags. It uses
the same random draws. With no sealed release, it checks a unit fixture.
"""

import gzip
import json
import unittest

from field_panel.controls import Coin
from field_panel.report import FIRST
from field_panel.worlds import Tape, bundle


class DirectCheck(unittest.TestCase):
    def examine(self, tape, row):
        task, cut, a = tape.task, tape.cut, tape.a
        actions = list(map(int, row["actions"]))
        rates = [0.5] * 128
        checks = []

        def hidden(t):
            return row["branch"] == "null" and t >= cut

        def count(t, target, response):
            checks.append((t, actions[t] == target, actions[t] == response))

        if task in ("gap", "route"):
            for j in range(56):
                start = 2 * j + max(0, j - 40)
                end = start + 1 + (j >= 40)
                index = end if task == "gap" else start
                target = tape.other[j] if hidden(index) else (a ^ tape.bits[j] if task == "gap" else a)
                count(index, target, target)
                rates[end] = 0.85 if actions[index] == target else 0.15
        elif task == "resource":
            previous = 1 - a
            for t in [*range(64), *range(65, 128, 2)]:
                count(t, a if hidden(t) else 1 - previous, 1 - previous)
                rates[t] = 0.25
                if actions[t] == a:
                    rates[t] = 0.70 if hidden(t) else 0.45 if previous == a else 0.95
                previous = actions[t]
        else:
            for t, x in enumerate(actions):
                if task in ("swap", "silent"):
                    target = 1 - a if t >= cut and not hidden(t) else a
                    count(t, target, 1 - a)
                    if task == "swap":
                        rates[t] = 0.80 if x == target else 0.20
                    else:
                        rates[t] = 0.65 if x == a else 0.95 if target != a else 0.35
                else:
                    target = tape.other[t] if hidden(t) else (a ^ tape.bits[t] if task == "cue" else a)
                    count(t, target, target)
                    rates[t] = 0.85 if x == target else 0.15

        before = [v for t, v, _ in checks if t < cut][-16:]
        after = [v for t, v, _ in checks if t >= cut]
        self.assertEqual(row["before"], sum(before))
        self.assertEqual(row["first"], after[0])
        self.assertEqual(row["hit"], sum(after))
        self.assertEqual(row["total"], len(after))
        self.assertEqual(row["respond"], sum(v for t, _, v in checks if t >= cut))
        self.assertAlmostEqual(row["expected"], sum(rates))
        received = "".join("1" if coin < p else "0" for coin, p in zip(tape.coins, rates, strict=True))
        self.assertEqual(row["rewards"], received)

    def test_indexed_accounting(self):
        for row in bundle("unit", 0, "coin", Coin):
            self.examine(Tape("unit", 0, row["task"]), row)

    @unittest.skipUnless((FIRST / "records.json.gz").is_file(), "No first release in this checkout")
    def test_entire_first_release(self):
        records = json.loads(gzip.decompress((FIRST / "records.json.gz").read_bytes()))
        n_lives = 0
        for data in records.values():
            for n, rows in data["blocks"].items():
                for row in rows:
                    self.examine(Tape("first", int(n), row["task"]), row)
                    n_lives += 1
        self.assertEqual(n_lives, 1440)
