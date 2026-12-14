from itertools import product
from random import Random
import unittest

from transfer.wake import Wake,Shortcut,Voucher,OnlyNext,pathways,Trail
from transfer.sluice import Sluice,oracle,current,VALUES,PLAN


class Toy(Sluice):
    count=1536


class Laboratory(unittest.TestCase):
    def test_chain(self):
        rng=Random(2)
        def bit():
            return rng.choice((-1,1))
        old=(1,-1,1,-1)
        rows=[]
        for _ in range(64):
            a=bit()
            new=(bit(),-a*old[0],-old[1],-old[2])
            rows.append((old,a,new))
            old=new
        expected=(None,Trail(1,-1,0),Trail(2,1,0),Trail(3,-1,0))
        for d in (1,16):
            self.assertEqual(pathways(rows,32,d),expected)
        old,a,new=rows[-1]
        rows[-1]=old,a,(new[0],-new[1],*new[2:])
        self.assertEqual(pathways(rows,32,1),(None,)*4)
        self.assertEqual(pathways(rows,32,16)[-1],expected[-1])

    def test_bellman(self):
        # Independent full backward induction, including hidden switching.
        n=37
        cut=18
        for da,db in ((3,11),(11,3)):
            for wire,law in product((False,True),PLAN["laws"]):
                cot,(base,a,b)=oracle(n,wire,da,db,cut,law)
                fut={(g,m):0 for g,m in product(range(2),repeat=2)}
                for i in reversed(range(n)):
                    v={}
                    for g,m in fut:
                        total=0
                        for s,t,h,p in VALUES:
                            vals=[]
                            for cmd in (-1,1):
                                z=current(law,i,cut)
                                x=(1+(z*cmd*p if z else s))//2
                                future=fut[m,x] if wire else (fut[x,1]+fut[x,0])/2
                                price=24*s*g*(i+da<n)+21*t*h*(i+db<n)
                                vals.append(cmd*price+future)
                            self.assertAlmostEqual((vals[1]-vals[0])/2,price+p*cot[i])
                            total+=max(vals)
                        v[g,m]=total/16
                    fut=v
                for (g,m),value in fut.items():
                    self.assertAlmostEqual(value,base+a*g+b*m)

    def test_sensor(self):
        for task,law in product(PLAN["tasks"],PLAN["laws"]):
            w=Toy("test","short",-8,task,law)
            p=w.sensor((1,1,1,1),(1,0,1),.375)
            self.assertEqual(p[w.v],.375)
            q=w.sensor((1,-1,1,1),(1,0,1),.375)
            self.assertEqual(sum(u!=v for u,v in zip(p,q,strict=True)),1)
            for i in (w.cut-1,w.cut):
                a=w.advance(i,1,w.start)
                b=w.advance(i,-1,w.start)
                self.assertNotEqual(a[2],b[2])
                self.assertEqual(a[w.wire]!=b[w.wire],bool(current(law,i,w.cut)))

    def test_replay(self):
        for learner in (Wake,Shortcut,Voucher,OnlyNext):
            w=Toy("test","long",-6,"wire","reverse")
            r=w.external("x",{"x":learner})
            self.assertEqual(w.external("x",{},r["tapes"])["score"],r["score"])
            self.assertGreaterEqual(r["score"]["regret"],0)
            bills=r["tapes"][1]
            r["tapes"][1]=str(1-int(bills[0]))+bills[1:]
            with self.assertRaises(ValueError):
                w.external("x",{},r["tapes"])
