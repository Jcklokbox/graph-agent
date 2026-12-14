from collections import Counter
from itertools import combinations
from math import comb
from unittest import TestCase

from transfer.quotient import direction, expected_directions, rank, Fiber
from transfer.recoding import code, pack, unpack
from transfer.test_mirror import FixedAction
from transfer.world import Mirror


class TestGeometry(TestCase):
    def test_inverse_exists_and_direction(self):
        for seed in range(20):
            for layout in ("woven","twist"):
                table,mask = code(layout,5,seed%5,seed)
                self.assertEqual(len(set(table)),32)
                diffs = {pack(w) ^ pack(table[i ^ (1 << (seed%5))]) for i,w in enumerate(table)}
                if layout == "woven":
                    self.assertEqual(diffs,{mask})
                    self.assertGreater(mask.bit_count(),1)
                else:
                    self.assertIsNone(mask)
                    self.assertGreater(len(diffs),1)

    def test_search_fee_by_enumeration(self):
        for size in range(2,9):
            counts = Counter()
            for words in combinations(range(8),size):
                for v in range(1,8):
                    counts[sum((x ^ v) in words for x in words)] += 1
            for n in range(2, size+1, 2):
                empirical = sum(c for k,c in counts.items() if k>=n)/comb(8,size)
                self.assertAlmostEqual(expected_directions(3,size,n),empirical)

    def test_no_credit_for_full_cube(self):
        self.assertIsNone(direction([unpack(i,5) for i in range(32)]))
        self.assertEqual(rank({0,1,2,4,8,16}),5)
        self.assertEqual(rank({7,8,9,6}),2)

    def test_pairs_with_equal_actions(self):
        for role in ("free","joint"):
            a = Mirror("codes-test","reed",0,"early","axis_"+role)
            b = Mirror("codes-test","reed",0,"early","woven_"+role)
            self.assertEqual(a.play(FixedAction),b.play(FixedAction))
            self.assertNotEqual(a.trials[0].frames,b.trials[0].frames)

    def test_canonical_relabeling(self):
        a = Mirror("codes-test","reed",0,"early","axis_joint")
        b = Mirror("codes-test","reed",0,"early","woven_joint")
        self.assertEqual(a.play(Fiber),b.play(Fiber))
        self.assertEqual(a.trials[0].mask == a.direction,b.trials[0].mask == b.direction)

    def test_only_abstention_allows_a_retry(self):
        from transfer.quotient import Patient

        class Count(Patient):
            def select(self, words):
                self.log.append(len(words))
                self.mask = 1 if len(words) >= self.threshold else None
                self.origins = {}
                return 0 if self.mask else None

        for threshold, log in ((64,[64]),(128,[64,128]),(256,[64,128,256]),(512,[64,128,256])):
            x = Count(4,2,3)
            x.log, x.threshold = [], threshold
            for i in range(300):
                x.step((i%2,0,1,.5))
                x.learn(((i+1)%2,0,1,.5))
            self.assertEqual(x.log,log)
            self.assertEqual(x.events,300)
            self.assertIsNone(x.prefix)
