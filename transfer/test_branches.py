import unittest
from transfer.challenge import _World
from transfer.branches import Branches,LAWS
from transfer.vow import Neighborhood,PrivateVow,Vow


def case(mode,law,i=0):
    return Branches("unit:twin","drift",i,mode,law)


class ShopTests(unittest.TestCase):
    def test_structure(self):
        for mode in ("private","public"):
            for i in range(8):
                w=case(mode,"DR",i)
                self.assertEqual([w.shop[j] for j in w.disputes[:4]],[0,1,0,1])
                self.assertEqual(len(w.disputes),64)
                for j,k in zip(w.disputes[:2],w.disputes[2:4],strict=True):
                    self.assertNotEqual(w._trials[j].target,w._trials[k].target)
                first=w.disputes[0]
                self.assertEqual(w.fork[first],sum(len(t.transit)+3 for t in w._trials[:first+1])-2)
                self.assertTrue(all(0<=q<w._turns for q in w.fork.values()))

    def test_successor_overlap(self):
        for mode in ("private","public"):
            w=case(mode,"DR")
            seen={}
            codes={}
            for n in range(3):
                env=_World(w.actual)
                x=w.frame(env.start(),env)
                for t in w._trials:
                    j=env.i
                    for _ in range(len(t.transit)+1):
                        x=w.frame(env.step(2),env)
                    if t.deferred:
                        u=w.shop[j],t.echo
                        self.assertEqual(codes.setdefault(u,x),x)
                    x=w.frame(env.step(n),env)
                    if t.deferred:
                        z=x[:w.vi]+x[w.vi+1:]
                        seen.setdefault(u,set()).add(z)
                    x=w.frame(env.step(2),env)
            self.assertEqual(len(set(codes.values())),4)
            for a in (0,1):
                self.assertTrue(seen[a,0]&seen[a,1])
                self.assertEqual(bool(seen[a,0]&seen[1-a,1]),mode=="public")

    def test_no_labels_and_exact_paid_prefix(self):
        for cls in (Neighborhood,PrivateVow,Vow):
            cases=[case("private",law,2) for law in LAWS]
            tapes=[w.external("policy",{"policy":cls})["tapes"] for w in cases]
            before=cases[0].fork[cases[0].disputes[0]]+1
            for w,t in zip(cases,tapes,strict=True):
                self.assertEqual(t[0][:before],tapes[0][0][:before])
                self.assertEqual(t[1][:before],tapes[0][1][:before])
                self.assertEqual(w.external("",{},saved=t)["tapes"],t)
