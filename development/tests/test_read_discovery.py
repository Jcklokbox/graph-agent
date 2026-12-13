"""Saved summaries must not collapse ties, leading zeros or unavailable scores."""

import unittest
from io import StringIO

from eval.scripts.read_discovery import REPORTS, read


class EvidenceReader(unittest.TestCase):
    def test_numeric_fields_votes_and_missing_values_are_distinct(self):
        source = StringIO(
            "block,policy,world,payoff,late,votes,targets,brier\n"
            "0,current,constant,97,28,...,000,\n"
            "1,tree,constant,140,51,001,001,0.135\n"
        )
        first, second = read(source, REPORTS["direct"][0])
        self.assertIsNone(first.brier)
        self.assertEqual(first.targets, "000")
        self.assertFalse(first.passed)
        self.assertEqual(second.votes, "001")
        self.assertEqual(second.brier, 0.135)
        self.assertEqual(second.payoff, 140)
        self.assertTrue(second.passed)

    def test_headers_missing_fields_and_extra_fields_fail_closed(self):
        header = "block,changed,bad,policy,votes,targets\n"
        for data in ("", "block,changed\n", header + "1,0,1,rule,10\n", header + "1,0,1,rule,10,10,extra\n"):
            with self.assertRaises(ValueError):
                read(StringIO(data), REPORTS["relay"][0])
