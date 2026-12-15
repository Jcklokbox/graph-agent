"""Test the new law and score boundaries without any registered calendar."""
from unittest import TestCase

from transfer.passage import Passage,FIELDS
from transfer.switchboard import CASES,source,edited


class PassageTest(TestCase):
    def test_schedule(self):
        p=object.__new__(Passage)
        p.opening=5
        p.conditional=7
        p.back=12
        for law in p.laws:
            p.law=law
            self.assertEqual(tuple(map(p.price,[4,5,6,7,11,12])),
                             ("same",*(["same"]*2 if law=="same" else ["other"]*2),law,law,"same"))
        self.assertEqual(p.split("other"),7)
        self.assertEqual(p.split("same"),5)

    def test_key(self):
        p=object.__new__(Passage)
        p.order=tuple(range(13))
        p.signs=(1,)*13
        p.v=13
        for b,d,k,u,c in CASES:
            for s in (-1,1):
                x=p.display((0,0,s,1,1),(1,b,d,k,-1,1,0),u,c,.5)
                self.assertEqual((2*x[12]-1)*(2*x[2]-1),c)

    def test_score(self):
        x="".join(str(int((p*u if b else p)>0)) for b,p,k,u,c in CASES)
        e=edited(x,"other",1)
        self.assertEqual(e["clash"],100)
        self.assertEqual(e["false"],0)
        self.assertEqual(e["flips"],0)
        self.assertEqual(source("other",-1,1,1),1)
        p=object.__new__(Passage)
        rows=p.record(lambda a,b,*_:b-a,[e]*4)
        self.assertEqual(set(rows),set(FIELDS)-{"expected","earned","trained","cash"})
        self.assertEqual(tuple(rows[k] for k in ("next","global","warm","conflict","recover","returned")),
                         (64,48,64,96,64,48))
