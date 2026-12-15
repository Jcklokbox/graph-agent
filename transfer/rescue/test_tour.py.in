"""Synthetic splice, cash, coin and exposure checks; no research outcomes."""
from random import Random
from unittest import TestCase

from transfer.tour import PLAN, Relay, Tour, TOTAL, VISITS


class Reader:
    def __init__(self,width,n,v,seed):
        assert (width,n)==(13,2)
        self.v=v
        self.rng=Random(seed)
        self.moves=[]
        self.bills=[]

    def step(self,x):
        if self.bills and self.bills[-1]!=x:
            raise ValueError("Different frame after feedback")
        self.moves.append(x)
        return int(self.rng.random()<.5)

    def learn(self,y):
        if len(self.moves)!=len(self.bills)+1 or y[self.v] not in (0,1):
            raise ValueError("Wrong cash")
        self.bills.append(y)


def frame(bits,port,cash):
    return (*bits[:port],cash,*bits[port:])


class TourTest(TestCase):
    def test_one_bill_and_new_display(self):
        relay=Relay(Reader,4,913)
        relay.begin(4)
        relay.step(frame((0,)*12,4,.5))
        relay.learn(frame((0,)*12,4,1))
        self.assertFalse(relay.actor.bills)  # Placeholder not seen.
        relay.begin(12)
        relay.step(frame((1,)*12,12,.5))
        self.assertEqual(relay.actor.bills,[frame((1,)*12,4,1)])
        relay.learn(frame((0,)*12,12,0))
        relay.finish()
        self.assertEqual((relay.openings,relay.steps,relay.bills),(1,2,2))
        self.assertEqual(relay.actor.bills[-1],frame((0,)*12,4,0))

    def test_coins_and_resets(self):
        rng=Random(802)
        expected=[int(rng.random()<.5) for _ in range(64)]
        for assisted in (False,True):
            relay=Relay(Reader,2,802,assisted)
            choices=[]
            for i in range(64):
                port=i%13
                relay.begin(port)
                choices.append(relay.step(frame((1,)*12,port,.5)))
                relay.learn(frame((0,)*12,port,i%2))
            relay.finish()
            self.assertEqual(relay.openings,64 if assisted else 1)
            self.assertEqual(choices,expected)
            self.assertEqual(relay.bills,64)

    def test_ill_formed(self):
        relay=Relay(Reader,5,62)
        relay.begin(5)
        y=frame((0,)*12,5,.5)
        self.assertRaises(ValueError,relay.learn,y)
        relay.step(y)
        self.assertRaises(ValueError,relay.step,y)
        self.assertRaises(ValueError,relay.begin,5)
        self.assertRaises(ValueError,relay.learn,y)
        self.assertRaises(ValueError,relay.finish)

    def test_pair(self):
        x,y=(Tour(PLAN["namespace"],"long",2,t,w)
             for t,w in (("wide","carry"),("narrow","trick")))
        self.assertEqual(TOTAL,9344)
        self.assertEqual(len(set(PLAN["fields"])),len(PLAN["fields"]))
        self.assertCountEqual(x.order,VISITS)
        self.assertEqual(x.order,y.order)
        for k in ("v","order","offset","orientation"):
            self.assertEqual(getattr(x.out,k),getattr(y.home,k))
        self.assertNotEqual(x.out.stream,x.home.stream)
