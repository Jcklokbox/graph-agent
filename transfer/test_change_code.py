"""Check the odds, time direction and resulting paid-neutral alarm."""
from itertools import product
from math import exp,log
from random import Random
from unittest import TestCase

from transfer.change_code import Alarm,savings


def forecast(bits):
    odds=[1.]*4
    counts={}
    for i,b in enumerate(bits):
        rows=[(1,0,b)]
        if i:
            rows.append((2,0,b^bits[i-1]))
        if i>=2:
            rows.append((3,bits[i-2:i],b))
        for j,key,y in rows:
            pair=counts.setdefault((j,key),[0,0])
            odds[j]*=(1+2*pair[y])/(1+sum(pair))
            pair[y]+=1
    return log(sum(odds)/4)


class AlarmTests(TestCase):
    def test_prices(self):
        for n in range(2,11):
            total=0.
            for bits in product((0,1),repeat=n):
                word=sum(b<<j for j,b in enumerate(reversed(bits)))
                score=savings(word,n)
                self.assertAlmostEqual(score,forecast(bits))
                total+=exp(score)
            self.assertAlmostEqual(total,2**n)

    def test_edge(self):
        w=Alarm(3)
        for _ in range(160):
            self.assertIsNone(w.read([0,0,0]))
        k,c=None,None
        for j in range(20):
            alarm=w.read([1,1,1])
            if alarm is not None:
                k,c=alarm
                break
        self.assertEqual(k,8)
        self.assertGreater(c,0)
        for _ in range(64):
            self.assertIsNone(w.read([1,1,1]))

    def test_inversion(self):
        x,y=Alarm(8),Alarm(8)
        rng=Random(7)
        for i in range(1025):
            bits=[rng.randrange(2) if i%101>=30 else j%2 for j in range(8)]
            a,b=x.read(bits),y.read([1-z for z in bits[::-1]])
            self.assertEqual(a is None,b is None)
            if a:
                self.assertEqual(a[0],b[0])
                self.assertAlmostEqual(a[1],b[1])
