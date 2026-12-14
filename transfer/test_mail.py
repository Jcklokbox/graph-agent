from itertools import product
from random import Random
import unittest

from transfer.mail import FORK,Mail,decision
from transfer.postal import Postal,Present,Envelope,Clock
from transfer.station import Archive,Station,moments


class Meter(unittest.TestCase):
    def test_prices(self):
        from numpy import array
        rng=Random(33)
        x=array([[rng.choice((-1,1)) for j in range(4)]+[rng.choice((-1,0,1))]
                  for i in range(19)],float)
        w=array([rng.choice((1.,.4375)) for i in x])
        u=array([rng.choice((-.25,1.,1.75)) for i in x])
        cash=array([rng.choice((0.,1.,.25)) for i in range(22)])
        num,mass=moments(x,u,w,cash,4,4)
        for i,k,g in product(range(5),range(4),range(9)):
            rows=[j for j,v in enumerate(x) if not g or v[(g-1)//2]==1-2*(g%2)]
            self.assertEqual(num[i,k,g],sum(u[j]*x[j,i]*(cash[j+k]-.5) for j in rows))
            self.assertEqual(mass[i,g],sum(w[j]*x[j,i]**2 for j in rows))

    def test_signed_delayed_gate(self):
        bank=Station(4,1024,8)
        rng=Random(9827)
        pending=[.5]*5
        support=0
        for i in range(1024+14):
            bits=tuple(rng.choice((-1,1)) for k in range(4))
            a=rng.choice((-1,1))
            pending.append(.5-.375*bits[1]*a*(bits[3]<0))
            bank.remember(bits,a,1,pending.pop(0))
            support+=i<1024 and bits[3]<0
        price,=bank.fit()
        self.assertEqual((price.column,price.lag,price.gate,price.polarity),(1,5,3,-1))
        self.assertAlmostEqual(price.price,-.375*support/(support+1))

    def test_latch(self):
        bank=Archive(2,3)
        for pair in ((1,1),(-1,-1),(-1,1)):
            bank.past.appendleft(pair)
        self.assertEqual(bank.address((1,-1)),(1,-1,-1,1,-1,1,1,1,-1,-1,-1,1))
        bank.past.appendleft((-1,-1))
        self.assertEqual(bank.address((1,1))[6:8],(0,0))

    def test_actions(self):
        x=(0,1,0,.5,0)
        for cls in (Postal,Present,Envelope,Clock):
            a=cls(5,2,3,9)
            with self.assertRaises(ValueError):
                a.learn(x)
            for i in range(512):
                self.assertIn(a.step(x),(0,1))
                with self.assertRaises(ValueError):
                    a.step(x)
                a.learn(x)
            self.assertFalse(a.links)
            self.assertFalse(a.map.edges and cls is Envelope)
            with self.assertRaises(ValueError):
                cls(5,3,1,8)


class Synthetic(unittest.TestCase):
    def test_oracle(self):
        for sign,(s,t,p,q) in product((-1,1),FORK):
            def price(a):
                # Average the best settlement bid over a fresh S.
                # Fixing the future second quote's direction does
                # not affect this expectation.
                base=a*(21*s+25*t)
                return base+sum(abs(21*z*(a==p*sign)+25*q) for z in (-1,1))/2
            a=decision(s,t,p,q,sign)
            self.assertGreater(price(a),price(-a))

    def test_transmission(self):
        for task in ("now","recent","letter"):
            for law in ("carry","trick"):
                w=Mail("artificial","long",-4,task,law)
                state=w.start
                mark=previous=1
                for i,((s,t,p),lit,*_) in enumerate(w.stream[:-1]):
                    x=w.sensor(i,state,.5)
                    reals=(*x[:w.v],*x[w.v+1:])
                    def bit(j):
                        return reals[w.order.index(j)]^w.offset[j]
                    self.assertEqual(2*bit(1)-1,t)
                    self.assertEqual(bit(6),lit)
                    self.assertEqual(w.targets[i],dict(now=t,recent=previous,letter=mark)[task])
                    if lit:
                        mark=t
                    previous=t
                    if i in w.events:
                        self.assertEqual((bit(2),bit(3)),(1,1))
                        for a in (-1,1):
                            n=w.advance(i,a,state)
                            for b in (-1,1):
                                g,_,_,_,h,_=w.advance(i+1,b,n)
                                self.assertEqual((g,h),(a==w.sign*p,w.queue[i]))
                    state=w.advance(i,(-1)**i,state)
