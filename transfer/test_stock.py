import unittest
from transfer.stock import Stock
from transfer.sequence import Flat


class StockTests(unittest.TestCase):
    def test_affordability(self):
        for old,new in (("shared","split"),("raw","merge")):
            x,y=[Stock("toy","four",3,"first",law) for law in (old,new)]
            self.assertEqual(x.inputs,y.inputs)
            self.assertEqual(x.draws,y.draws)
            self.assertEqual(x.cycles,y.cycles)
            for j,(_,t,z) in enumerate(x.cycles):
                for p in (*range(4),None):
                    for a in range(4):
                        diff=x.charge(t,a,p)!=y.charge(t,a,p)
                        self.assertEqual(diff,j>=x.cut and p not in (None,x.c,a) and a==x.wants(z))

    def test_collect_and_rerate(self):
        for law in ("shared","raw","split","merge"):
            x=Stock("toy","coin",2,"last",law)
            q=x.external("flat",{"flat":Flat})
            p=x.external("x",{},q["tapes"])
            self.assertEqual(q["score"],p["score"])
            seen=[int(q["tapes"][0][x.cycles[j-1][1]]) for j,_ in q["tapes"][2]]
            self.assertEqual(len(seen),len(set(seen)))
            self.assertEqual(q["score"]["found"],100*(len(seen)==3))

    def test_stationary_reference(self):
        # d is the continuation-price difference: rest minus harvest.
        # In raw, the next desired harvest has the same identity only half the time.
        for share in (1.,.5):
            d=share*(95-25)/(1+share)
            self.assertAlmostEqual(d,share*(95-25-d))
            self.assertGreater(25+d,45)
            self.assertLess(25+d,95)
