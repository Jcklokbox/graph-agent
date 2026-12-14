from random import Random
import unittest

from field_panel import metrics,worlds
from field_panel.controls import Coin,TwoStep
from field_panel.report import inspect
from transfer.meter import metered
from transfer.repeat import Repeat,pooled
from transfer.screened import Screen,Screened
from transfer.together import Together


class Test(unittest.TestCase):
    def test_matched_sensors(self):
        frames=tuple(Screen(Coin(33),"x",name) for name in ("still","blink","rain"))
        a,b,c=frames
        rng=Random(76)
        x=(1,0,0,.5)
        for _ in range(50):
            views=[f.read(x) for f in frames]
            self.assertEqual({f[-1] for f in views},{x[-1]})
            self.assertLessEqual(sum(u!=v for u,v in zip(*views[:2])),1)
            for f in frames:
                r=f.read(x)
                for j in range(3):
                    k=f.order.index(j)
                    self.assertEqual(r[k]^f.mask[j],x[j])
                f.step(x)
            x=tuple(rng.randrange(2) for _ in range(4))
            for f in frames:
                f.learn(x)
        self.assertEqual(a.time,b.time)
        self.assertEqual(b.frames,c.frames)

    def test_exact_relabel(self):
        original=worlds.bundle("test:x",-47,"two",TwoStep)
        for world in (Repeat("test","x",-47,"field","open"),
                      Screened("test:x","x",-47,"field","still")):
            row=world.external("two",{})
            self.assertEqual(row["tapes"],original)
            self.assertEqual(row["score"],world.external("two",{},original)["score"])

    def test_panel_identity(self):
        blocks=[inspect(worlds.bundle("test:x",j,"two",TwoStep),"test:x",j,"two") for j in range(12)]
        original=metrics.summary(blocks)
        combined=pooled(blocks,[original])
        self.assertEqual(combined["coverage"],original["coverage"])
        for task in worlds.TASKS:
            for k,v in combined["scores"][task].items():
                self.assertEqual(v,original["scores"][task][k])

    def test_actor(self):
        sample=Screened("test","x",-47,"field","rain")
        row=metered(sample,"trial",Together)
        self.assertEqual(row["score"],sample.external("trial",{"trial":Together},row["tapes"])["score"])
