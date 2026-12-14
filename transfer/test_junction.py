from itertools import product
from random import Random
import unittest

from transfer.circuit import Circuit,Neighbor,Conditional,Reconciled,Window,Rule,infer
from transfer.junction import Junction,PLAN


class Toy(Junction):
    count=1536


class Hidden(unittest.TestCase):
    def test_chain_and_absence(self):
        # Before the first joint purchase no sequence of commands can
        # open/close G. On it there are two lawful readings of M.
        for t in PLAN["tasks"]:
            u,v=(Toy("unit","short",-7,t,l) for l in PLAN["laws"])
            a=b=u.start
            self.assertEqual(u.stream,v.stream)
            self.assertEqual(u.cut,v.cut)
            for i in range(u.cut):
                self.assertNotEqual(u.switches(i),(1,1))
                self.assertEqual(u.advance(i,1,a),v.advance(i,1,a))
                a=u.advance(i,1,a)
                b=u.advance(i,-1,b)
                self.assertEqual(a[0],b[0])
            i=u.cut
            self.assertEqual((a[0],u.stream[i][1],u.switches(i)),(0,0,(1,1)))
            for cmd in (-1,1):
                x=u.advance(i,cmd,a)
                y=v.advance(i,cmd,a)
                self.assertNotEqual(x[1],y[1])
                self.assertEqual(x[0],y[0])
                self.assertNotEqual(u.advance(i+1,1,x)[0],v.advance(i+1,1,y)[0])

    def test_price(self):
        # An exact passive condition and a separate conditional actuator.
        rng=Random(7)
        def sign():
            return rng.choice((-1,1))
        rows=[]
        for _ in range(128):
            x,y,z=sign(),sign(),sign()
            a=sign()
            rows.append(((x,y,z),a,(-y if z==1 else sign(),z*a if y==-1 else sign(),x)))
        w=Window(rows,1,1)
        self.assertEqual(w.links(0),(Rule(-1,1,False,((2,1),)),))
        self.assertEqual(w.links(1),(Rule(1,2,True,((1,-1),)),))
        self.assertEqual(w.links(2),(Rule(1,0,False,()),))
        self.assertIsNone(infer(w.links(0),(1,1,None)))
        self.assertIsNone(infer(w.links(1),(1,-1,1)))
        self.assertEqual(infer(w.links(1),(1,-1,1),-1),-1)
        self.assertIsNone(infer(w.links(0)+w.links(2),(1,1,1)))

    def test_replay(self):
        for method in (Circuit,Neighbor,Conditional,Reconciled):
            w=Toy("toy","long",-9,"inverted","trick")
            r=w.external("x",{"x":method})
            self.assertEqual(w.external("x",{},r["tapes"])["score"],r["score"])
            self.assertEqual(len(r["tapes"][2]),32)
            bad=r["tapes"][1]
            r["tapes"][1]=str(1-int(bad[0]))+bad[1:]
            with self.assertRaises(ValueError):
                w.external("x",{},r["tapes"])
