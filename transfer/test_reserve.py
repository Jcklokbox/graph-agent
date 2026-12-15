from random import Random
from unittest import TestCase

from transfer.reserve import Tab,Reserve,Yesterday,signature
from transfer.lagbook import Link


class Tests(TestCase):
    def test_lag_and_price(self):
        rng=Random(4)
        q=Link(22.,.14,3,0,1,-1)
        histories=[]
        j=Tab(q,4,32)
        ok=[]
        a=[]
        for i in range(121):
            cmd=rng.choice((-1,1))
            x=rng.choice((-1,1))
            enabled=i%2==0
            a.append(cmd*x)
            paid=(.5-(.4 if i>=70 else -.4)*a[i-3]) if i>=3 else .5
            histories.append((bytes((1+x,0 if enabled else 2)),cmd,1,paid))
            j.observe(histories,i+1,2)
            self.assertEqual(len(j.days),max(0,min(32,i-8)))
            offer=j.offer(2.)
            if i in (45,120):
                ok.append(offer)
        self.assertGreater(ok[0].price,.3)
        self.assertLess(ok[1].price,-.3)
        self.assertEqual(signature(q),signature(ok[1]))

    def test_simple(self):
        q=Link(12.,.3,5,0,1,-1)
        for cls in (Reserve,Yesterday):
            x=cls(4,2,0,14)
            x.saved[signature(q)]=Tab(q,0,32)
            self.assertEqual(x.price(),(q,) if cls is Yesterday else ())
            x.links=(Link(13.,-.22,5,1,0,1),)
            self.assertFalse(x.price())

    def test_small(self):
        rng=Random(12)
        x=Reserve(4,2,0,31)
        for i in range(780):
            z=(.5,1,0,1)
            x.step(z)
            x.learn((rng.random(),0,1,1))
            self.assertTrue(len(x.saved)<=8)
            terms=(*x.loans,*x.links)
            self.assertLessEqual(len(terms),x.ledger.limit)
            self.assertEqual(len(terms),len({q.lag for q in terms}))
