"""A rehearsal exercises identities, negative controls and gating, not the new populations."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from revisit.contest import COHORTS, PART, games, record, signature
from revisit.contest_actors import FAST, FULL, REMOVALS, build
from revisit.contest_report import compare
from revisit.lives import REHEARSAL, SETS, TASKS, N, play, tape
from revisit.track import canonical


class Identity(TestCase):
    def setUp(self):
        self.cases = {("practice", i, f): tape("practice", i, f) for i in range(PART) for f in TASKS}

    def test_dry_factories(self):
        g = self.cases["practice", 0, "return"]
        for key in (*REMOVALS, "candidate", "linked"):
            make = build(key)
            self.assertEqual(play(g, make, True), play(g, make, True))

    def test_no_aliases(self):
        self.assertFalse(set(SETS).intersection(COHORTS))
        for name, start in (("practice", 0), ("bad", 0), ("reed", 0), (next(iter(COHORTS)), 1)):
            with self.assertRaises(ValueError):
                games(name, start)
        self.assertEqual(len(signature()), 64)

    def test_record_and_replay(self):
        with TemporaryDirectory() as d:
            path = Path(d)

            def read(create):
                return record(path, "views", "practice", 0, self.cases, create)

            _, made, rows = read(True)
            self.assertTrue(made)
            self.assertEqual(read(False), ("views", False, rows))
            file = next(path.glob("*.json"))
            data = json.loads(file.read_bytes())
            data["set"] = "wrong"
            file.write_bytes(canonical(data))
            with self.assertRaisesRegex(ValueError, "checksum"):
                read(False)
            del data["sha256"]
            data["sha256"] = sha256(canonical(data)).hexdigest()
            file.write_bytes(canonical(data))
            with self.assertRaisesRegex(ValueError, "identity"):
                read(False)


class Decision(TestCase):
    def setUp(self):
        self.cohorts = {x: REHEARSAL for x in ("sample-a", "sample-b", "sample-c")}
        metrics = "earned steady changed setup post_steady post_changed dividend contrast expected timely selection on_time acquisition hold use"
        self.tables = {}
        for name in FULL:
            default = dict.fromkeys(metrics.split(), 90.0 if name == "candidate" else 80.0)
            self.tables[name] = {(s, i, f): default for s in self.cohorts for i in range(N) for f in TASKS}

    def test_missing_real_competitors_cannot_pass(self):
        partial = compare({k: self.tables[k] for k in FAST}, self.cohorts)
        self.assertTrue(partial["clear_so_far"])
        self.assertFalse(partial["passed"])
        with self.assertRaises(ValueError):
            compare({}, self.cohorts)

    def test_rival_and_maintenance_have_vetoes(self):
        self.assertTrue(compare(self.tables, self.cohorts)["passed"])
        sample = self.tables["linked"]["sample-a", 0, "return"]
        sample["post_changed"] = 90.0
        self.assertFalse(compare(self.tables, self.cohorts)["passed"])
        sample["post_changed"] = 80.0
        self.tables["candidate"]["sample-a", 0, "return"]["hold"] = 68.0
        self.assertFalse(compare(self.tables, self.cohorts)["passed"])
