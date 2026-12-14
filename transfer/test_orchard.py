from itertools import product
import unittest

from transfer.orchard import Orchard, gaps
from transfer.sequence import Flat, Here, There, Path, Options, Site
from transfer.shelves import check_twins


class TestOrchard(unittest.TestCase):
    def make(self,task="onset",law="new",area="meter"):
        return Orchard("unit:synthetic",area,3,task,law)

    def test_dynamic_optimum(self):
        h,c,d=0,1,2
        p=[[45,25,10],[95,25,10],[45,25,10]]
        def total(start,actions):
            return sum(p[a][b] for a,b in zip((start,)+actions[:-1],actions,strict=True))
        for start in range(3):
            plans=list(product(range(3),repeat=4))
            best=max(total(start,seq) for seq in plans)
            for seq in plans:
                self.assertEqual(sum(gaps(p,start,seq)),best-total(start,seq))
        self.assertEqual(sum(gaps(p,h,[c,h,c,h])),0)
        self.assertEqual(sum(gaps(p,h,[h,h,h,h])),60)

    def test_invisible_to_habit(self):
        for task in ("onset","release","lure"):
            w = self.make(task)
            for u,a in product(range(w.k),repeat=2):
                changed = w.before[u][a]!=w.changed[u][a]
                expected = a==w.h and ((u!=w.c) if task=="release" else (u==w.c))
                self.assertEqual(changed,expected)
            flat = [w.h]*len(w.sites)
            standard = w.assess(flat)
            self.assertEqual(standard["absent"],0 if task=="release" else 100)
            if task=="onset":
                flat[w.cut]=w.c
                self.assertEqual(w.assess(flat)["first"],1)
                self.assertEqual(w.assess(flat)["lag"],1)
            if task=="lure":
                self.assertEqual(standard["fee"],0)

    def test_common_invitation_stream(self):
        actors=[actor(6,3,4,17) for actor in (Flat,Here,There,Path)]
        for t in range(100):
            x=(0,t%2,0,0,.7,1)
            choices=[actor.step(x) for actor in actors]
            self.assertEqual(len(set(a.forced for a in actors)),1)
            if actors[0].forced:
                self.assertEqual(len(set(choices)),1)
            for actor in actors:
                actor.learn(x)

    def test_short_and_long_returns(self):
        page = Site(2)
        page.previous = 0
        page.rates = lambda: ([.45,.25],[[.45,.25],[.95,.25]])
        self.assertGreater(page.scores(1)[0],page.scores(1)[1])
        self.assertLess(page.scores(2)[0],page.scores(2)[1])
        self.assertLess(page.scores(12)[0],page.scores(12)[1])
        page.rates = lambda: ([.63,.12],[[.63,.12],[.93,.12]])
        self.assertGreater(page.scores(2)[0],page.scores(2)[1])

    def test_twins(self):
        for area in ("meter","coin","third"):
            for actor in (Flat,Here,There,Path,Options):
                pair = []
                for law in ("same","new"):
                    w = self.make("onset",law,area)
                    row = w.life(actor(6,w.k,w.v,w.seed))
                    self.assertEqual(row,w.life(saved=row["tapes"]))
                    actions,bills = row["tapes"]
                    pair.append((actions,bytes.fromhex(bills)))
                self.assertGreater(check_twins(*pair),w.sites[w.cut])
