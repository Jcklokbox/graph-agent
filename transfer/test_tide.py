from random import Random
from unittest import TestCase
from transfer.tide import Tide,PLAN


class Physical(TestCase):
    def test_display(self):
        # Deliberately not part of the study.
        cases=[Tide("synthetic-test", "short",7,t,"trick") for t in PLAN["tasks"]]
        base=cases[0]
        rng=Random(9)
        state=base.start
        changed=flicker=0
        due=[50]*base.count
        crossing=False
        for j in range(base.off+512):
            a=rng.choice((-1,1))
            x,y,u,v=[w.sensor(j,state,1) for w in cases]
            self.assertEqual((x,y),(u,v))
            self.assertEqual(x[base.v],1)
            self.assertEqual(len(x),14)
            if base.on<=j<base.off:
                flicker+=x!=y
                changed+=cases[2].targets[j]!=base.targets[j]
            else:
                self.assertEqual(x,y)
            future=base.advance(j,a,state)
            for w in cases:
                self.assertEqual(w.advance(j,a,state),future)
            w=cases[2]
            s,t=w.wires["both" if w.on<=j<w.off else "same"][j]
            self.assertEqual((w.stream[j][0][0],w.targets[j]),(s,t))
            for lag,sign,gate,price in zip(w.delays,(s,t),(state[0],state[4]),w.prices(j)):
                due[j+lag]+=a*sign*gate*price
                crossing|=bool(gate and j<w.on<=j+lag)
            state=future
        self.assertGreater(min(flicker,changed),300)
        self.assertTrue(crossing)
        self.assertTrue(all(0<=x<=100 for x in due))
