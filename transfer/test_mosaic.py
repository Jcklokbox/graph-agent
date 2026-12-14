from itertools import product
from random import Random
import unittest

from transfer.junction import FRESH
from transfer.mosaic import Mosaic
from transfer.fragments import Fragments,SmallFragments,DeepCounts,FlatFragments,fits,predict,reading


class Mini(Mosaic):
    count=1536


class Learn(unittest.TestCase):
    def test_logic(self):
        frames=[]
        for _ in range(32):
            for a,w,x,y,z in product((-1,1),repeat=5):
                frames.append(((w,x,y,z),a,(a*w*x*y,1 if w==x==1 else -1,z,-z)))
        rules=fits(frames,4)
        for x,a,y in frames:
            self.assertEqual(tuple(predict(q,reading((*x,a))) for q in rules),y)
        self.assertIsNone(predict(rules[0],reading((1,1,None,1,1))))
        self.assertEqual(predict(rules[1],reading((-1,None,None,None,None))),-1)
        self.assertEqual(fits(frames,3)[0],())
        self.assertIsNone(predict(((1,1),(4,-1)),5))

    def test_causality(self):
        for law in ("carry","trick"):
            w=Mini("test","short",-5,"mixed",law)
            a=b=w.start
            for i in range(w.cut):
                a=w.advance(i,1,a)
                b=w.advance(i,-1,b)
                self.assertEqual(a[0],b[0])
            self.assertEqual(a[0],0)
            self.assertEqual(w.stream[w.cut][1],0)
            flags=[]
            for signs in FRESH:
                old=w.stream[w.cut]
                w.stream[w.cut]=(signs,*old[1:])
                found=[]
                for cmd in (-1,1):
                    state=w.advance(w.cut,cmd,a)
                    after=w.advance(w.cut+1,-1,state)[0]
                    found.append(after)
                h=w.wanted(signs)
                self.assertEqual(h is None,found[0]==found[1])
                if h is not None:
                    self.assertEqual(found,[int(h==-1),int(h==1)])
                flags.append(h)
                w.stream[w.cut]=old
            self.assertEqual(flags.count(None),4)
            self.assertEqual(flags.count(1),2)

    def test_payments(self):
        for learner in (Fragments,SmallFragments,DeepCounts,FlatFragments):
            w=Mini("test","long",-9,"mixed","trick")
            data=w.external("x",{"x":learner})
            self.assertEqual(w.external("x",{},data["tapes"])["score"],data["score"])
            self.assertEqual(data["score"]["probe_moves"],32)
