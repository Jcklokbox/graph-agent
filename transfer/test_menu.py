from itertools import product
import unittest

from transfer.fragments import reading
from transfer.menu import Menu,Footnote,Cautious,qualifier,addressed
from transfer.test_bargain import Mini
from transfer.test_mosaic import Mini as Tiny


class Unit(unittest.TestCase):
    def test_reversal(self):
        # One observed row of the table must not dictate the exception.
        tab=((1,-1),(2,1))
        rows=[((u,-1,v),a,(u,)) for u,v,a in product((-1,1),repeat=3)]*3
        self.assertIsNone(qualifier(rows,tab,0))
        rows.append(((1,1,-1),-1,(-1,)))
        first=qualifier(rows,tab,0,2)
        self.assertEqual(first,(8,False))
        self.assertIsNone(addressed(tab,first,reading((-1,1,1,-1))))
        self.assertEqual(addressed(tab,first,reading((-1,-1,1,-1))),-1)
        rows.append(((-1,1,1),1,(1,)))
        second=qualifier(rows,tab,0,2)
        self.assertEqual(second,(8,True))
        self.assertEqual(addressed(tab,second,reading((1,1,1,-1))),-1)
        self.assertIsNone(addressed(tab,second,reading((-1,None,1,1))))
        rows.append(((1,1,-1),-1,(1,)))
        self.assertIsNone(qualifier(rows,tab,0,2))

    def test_live(self):
        for cls in (Menu,Footnote,Cautious):
            for w in (Mini("test","long",-5,"straight","trick"),Tiny("test","short",-1,"mixed","carry")):
                data=w.external("x",{"x":cls})
                self.assertEqual(w.external("x",{},data["tapes"])["score"],data["score"])
