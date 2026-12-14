from unittest import TestCase

from transfer.aliases import adjacency, affinities, partners


class NeighborhoodChecks(TestCase):
    def test_order_and_relabeling(self):
        symbols = tuple("abcdbcabecabdceabcabdcea")
        swap = {s:i for i,s in enumerate("bdeca")}
        scores = affinities(symbols)
        changed = affinities([swap[x] for x in symbols])
        for x,m in scores.items():
            for y,v in m.items():
                self.assertAlmostEqual(v,scores[y][x])
                self.assertAlmostEqual(v,changed[swap[x]][swap[y]])
        self.assertEqual({swap[x]:swap[y] for x,y in partners(symbols).items()},
                         partners([swap[x] for x in symbols]))

    def test_no_fake_wrap_or_asymmetric_pair(self):
        a,b = adjacency("aaab")["a"]
        self.assertEqual(a["a"],2)
        self.assertEqual(a["b"],1)
        self.assertEqual(b["a"],2)
        self.assertEqual(b["b"],0)
        self.assertFalse(partners(""))
        self.assertFalse(partners("aaa"))
        matches = partners("abcadc"*30)
        self.assertEqual(matches["b"],"d")
        for p,q in matches.items():
            self.assertEqual(matches[q],p)
