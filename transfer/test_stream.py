from random import Random
from unittest import TestCase

from transfer.lagbook import Link
from transfer.retarget import Retarget
from transfer.stream import Stream,source
from transfer.weigh import retained,costs


class OneStream(TestCase):
    def test_address(self):
        self.assertEqual(source(2,4,1),"sensor[3] at now")
        self.assertEqual(source(6,4,1),"sensor[3] at previous")
        self.assertEqual(source(8+8+2,4,1),"sensor[3] at last prior sensor[2]=0 (16 frames)")
        self.assertEqual(source(8+20,4,1),"sensor[0] at last prior sensor[3]=1 (16 frames)")

    def test_parity(self):
        q=Random(7)
        for v in (0,2,4):
            a=Retarget(5,2,v,45)
            other=Stream(5,v,45)
            with self.assertRaises(ValueError):
                other.decision()
            for j in range(144):
                x=[q.randrange(2) for _ in range(4)]
                x.insert(v,q.random())
                if j:
                    a.learn(x)
                expected=a.step(x)
                self.assertEqual(other(x),expected)
                view=other.decision()
                self.assertEqual((view["tick"],view["action"]),(j+1,expected))
                self.assertEqual(a.last_decision,other.actor.last_decision)
            self.assertGreater(retained(a),0)

    def test_capture(self):
        app=Stream(4,1,7)
        app.actor.links=(Link(30.,.23,3,0,1,-1),)
        app([1,.5,0,1])
        first=app.decision()
        self.assertEqual(first["delayed"],.23)
        self.assertEqual(first["delayed_offers"][0]["when"],"sensor[2]=0")
        for bad in ((1,.5,2,1),(1,2,0,1),(0,.5,1),(1,float("nan"),0,1)):
            with self.assertRaises(ValueError):
                app(bad)
            self.assertEqual(first,app.decision())

    def test_timing(self):
        self.assertEqual(costs(range(1,101))["p95"],95)
        a=[0]*100
        self.assertGreater(retained([a,list(a)]),retained([a,a]))
