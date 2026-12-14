from copy import deepcopy
from itertools import product
from unittest import TestCase

from occasion.field import COUNT, REGIONS
from occasion.relay import METHODS, bundles, tally


class RelayChecks(TestCase):
    def test_unscored_receipts(self):
        # 56 is outside 0..19; use no qualification tapes.
        rec, rows, n = bundles("reed", 56, "books")
        self.assertEqual((rec, rows, n), bundles("reed", 56, "books", saved=rec))
        self.assertEqual(len(rows), 22)
        self.assertGreater(n, 10000)
        data = {key: rows for key in product(REGIONS, range(COUNT), METHODS)}
        report = tally(data)
        self.assertFalse(report["passed"])
        self.assertFalse(report["tests"]["gain:books"])
        self.assertEqual(report["difference"]["all"]["books"]["earned"]["mean"], 0.0)
        for k in ("plain", "town", "early"):
            altered = deepcopy(rec)
            if k == "town":
                altered[k]["street"]["steady"] = altered[k]["street"]["steady"][:-1]
            elif k == "plain":
                altered[k] = altered[k][1:]
            else:
                altered[k][0][1][0] = -1
            with self.assertRaises(ValueError):
                bundles("reed", 56, "books", saved=altered)
