import unittest

from graph_agent.routes import ContextAgent
from transfer.current import Current,Resident,Adjacent,CurrentRaw


class CurrentChecks(unittest.TestCase):
    def test_direct_absence(self):
        for cls in (Current,Resident,Adjacent,CurrentRaw):
            x=(1,.5,0)
            p,q=ContextAgent(3,2,1,3),cls(3,2,1,3)
            for i in range(280):
                self.assertEqual(p.step(x),q.step(x))
                self.assertEqual(q.resolution.basis,"ordinary")
                x=(1,.5,i%2)
                p.learn(x)
                q.learn(x)
            self.assertEqual(sum(len(v.paid) for v in q.guide.prices.values()),256)
            with self.assertRaises(RuntimeError):
                q.learn(x)

    def test_induced_order_on_actual_actions(self):
        p=Current(3,2,2,7)
        x=(1,1,.5)
        counter=awards=0
        for i in range(160):
            self.assertEqual(p.step(x),p.resolution.action)
            b=(i*43%17)<8
            x=(int(b),0,.5)
            p.learn(x)
            p.step(x)
            x=(0,1,.5)
            p.learn(x)
            a=p.step(x)
            counter+=p.resolution.basis=="order"
            awards+=(a==b)
            self.assertEqual(p.pending[:2],p.guide.pending[:2])
            x=(1,1,float(a==b))
            p.learn(x)
        self.assertGreater(counter,20)
        self.assertGreater(awards,80)
        self.assertEqual(p.guide.now,p.events)
        self.assertEqual(sum(sum(z.count) for z in p.sites.values()),p.events)

    def test_known_and_unknown_neighbors(self):
        p=Adjacent(3,2,2)
        a,b,c=(1,0),(0,1),(1,1)
        p._site(a).observe_exit(1,c)
        p._site(b).observe_exit(1,a)
        p._site(c).observe_exit(0,c)
        p.replies[2,(0,1),a]=-.7
        self.assertAlmostEqual(p.balance(a,2,(0,1)),-.7)
        self.assertEqual(p.balance(b,2,(0,1)),0.)
        self.assertAlmostEqual(p.balance(c,2,(0,1)),-.7)
        self.assertEqual(p.balance(c,2,(1,0)),0.)
