from random import Random
from unittest import TestCase

from transfer.lagbook import Link
from transfer.reserve import Tab,Reserve
from transfer.recast import Recast,PLAN,NAMES,messages
from transfer.recall import fork,check_prefix
from transfer.retarget import substitute,Retarget,Directory


class Tests(TestCase):
    def test_timing(self):
        rng=Random(72)
        lag=3
        q=Link(10.,.2,lag,3,2,-1)
        item=Tab(q,0,128)
        commands=[]
        rows=[]
        for i in range(600):
            arg,a=rng.choice((-1,1)),rng.choice((-1,1))
            active=rng.randrange(2)==0
            commands.append(a*arg if active else 0)
            marks=bytes([1+arg,1-arg,0 if active else 2,rng.choice([0,2]),1+arg,1])
            cash=.5-.4*commands[i-lag] if i>=lag else .5
            rows.append((marks,a,1,cash))
            item.observe(rows,i+1,15)
            offer=substitute(item,rows,15,3,[1],2.)
            if offer is not None:
                self.assertIn(offer.column,(3,4))
            if i<lag+15+6:
                self.assertIsNone(offer)
        self.assertEqual(offer.column,4)
        self.assertLess(offer.price,-.37)
        self.assertEqual(substitute(item,rows,15,3,[0],2.),item.offer(2.))
        self.assertEqual((offer.lag,offer.gate,offer.polarity),(3,2,-1))

    def test_shadows(self):
        w=Recast(PLAN["namespace"],"long",2,"wide","trick").home
        t=["01"*261+"1"]
        # Obtain a valid history with no use of payment information.
        class Choice:
            def __init__(self):
                self.a=iter(map(int,t[0]))
            def learn(self,x):
                pass
            def step(self,x):
                return next(self.a)
            def finish(self):
                pass
        orig=fork(w,"same",actor=Choice())
        a=messages(w)
        b={k:fork(w,"same",actor=Choice(),signals=a[k]) for k in NAMES}
        self.assertEqual(b["same"],orig)
        self.assertEqual(b["reverse"],fork(w,"both",actor=Choice()))
        self.assertEqual(len({pair[0][1] for pair in b.values()}),len(NAMES))
        check_prefix(b,NAMES)
        for k in NAMES:
            self.assertEqual(fork(w,"same",tape=b[k][0],signals=a[k]),b[k])

    def test_empty_roster(self):
        for cls in (Reserve,Directory,Retarget):
            actor=cls(5,2,1,1)
            self.assertEqual(actor.price(),())
