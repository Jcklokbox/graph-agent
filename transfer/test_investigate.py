from itertools import product
import unittest

from transfer.investigate import Visit, ArmAge, EdgeAge, LoopAge, ReachAge
from transfer.orchard import Orchard
from transfer.shelves import check_twins


class TestInvestigate(unittest.TestCase):
    def test_ages_tick_on_every_visit(self):
        page=Visit(2)
        for a in [1,0,0,0,0]:
            page.observe(a,.4)
        self.assertEqual(page.seen,[[5,0],[2,0]])
        self.assertEqual(page.now,5)
        self.assertEqual(page.pooled.missed,[0,4])
        self.assertEqual(page.rows[1].missed,[0,1])

    def test_single_forecast_matches_brute_force(self):
        for p in range(3):
            page=Visit(3)
            page.previous=p
            matrix=[[.13,.17,.73],[.22,.50,.63],[.83,.47,.41]]
            page.rates=lambda: ([.4]*3,matrix)
            page.now=36
            page.seen=[[16,3,33],[2,32,18],[12,24,6]]
            def value(a,b,i,j):
                def paid(u,v):
                    price=matrix[u][v]
                    if (u,v)==(i,j):
                        return min(1.,price+.04*(page.now-page.seen[u][v])**.5)
                    return price
                return paid(p,a)+.9*paid(a,b)
            prices=page.quotes()
            for a in page.arms:
                truth=max(value(a,b,i,j) for b,i,j in product(page.arms,repeat=3))
                self.assertAlmostEqual(prices["reach"][a],truth)
                self.assertAlmostEqual(prices["plain"][a],page.scores(2)[a])
                vals=[prices[key][a] for key in ("plain","edge","loop","reach")]
                self.assertEqual(vals,sorted(vals))

    def test_only_the_second_edge_is_old(self):
        page=Visit(2)
        page.previous=0
        page.rates=lambda:([.45,.25],[[.45,.25],[.45,.25]])
        page.now=81
        page.seen=[[81,81],[0,81]]
        t=page.quotes()
        self.assertLess(t["loop"][1],t["loop"][0])
        self.assertGreater(t["reach"][1],t["reach"][0])

    def test_synthetic_paired_histories(self):
        for method in (ArmAge,EdgeAge,LoopAge,ReachAge):
            pair=[]
            for law in ("same","new"):
                w=Orchard("synthetic:age","third",5,"release",law)
                actor=method(6,w.k,w.v,w.seed)
                row=w.life(actor)
                self.assertEqual(sum(p.now for p in actor.pages.values()),len(w.draws))
                self.assertEqual(row,w.life(saved=row["tapes"]))
                actions,bills=row["tapes"]
                pair.append((actions,bytes.fromhex(bills)))
            self.assertGreater(check_twins(*pair),w.sites[w.cut])
