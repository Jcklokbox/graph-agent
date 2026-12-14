from itertools import product
import unittest

from transfer.closure import AllRows,SomeRows,resolve,scope
from transfer.fragments import reading
from transfer.test_bargain import Mini


class Check(unittest.TestCase):
    def test_complete(self):
        # Exhaust all partial ternary tables and partial queries.
        items=tuple(product((-1,1),repeat=2))
        for outputs in product((-1,None,1),repeat=4):
            pairs=tuple(zip(items,outputs,strict=True))
            t=tuple((reading(row),v) for row,v in pairs if v is not None)
            for query in product((-1,1,None),repeat=2):
                possible={v for row,v in pairs if all(k is None or j==k for j,k in zip(row,query))}
                wanted=next(iter(possible)) if len(possible)==1 else None
                self.assertEqual(resolve(t,reading(query)),wanted)
                possible.discard(None)
                wanted=next(iter(possible)) if len(possible)==1 else None
                self.assertEqual(resolve(t,reading(query),False),wanted)
        self.assertEqual(scope(1|8|64),3|12|192)

    def test_table_and_patch(self):
        a=AllRows(5,2,4)
        tab=((1|4,-1),(1|8,-1),(2|4,1),(2|8,1))
        a.notes[0]=(tab,(32,True))
        self.assertEqual(a.answer(0,reading((1,None,1,1))),-1)
        self.assertEqual(a.answer(0,reading((1,None,-1,1))),1)
        self.assertIsNone(a.answer(0,reading((1,None,None,1))))

    def test_physical(self):
        w=Mini("test","short",-27,"straight","carry")
        for actor in (AllRows,SomeRows):
            row=w.external("x",{"x":actor})
            self.assertEqual(w.external("x",{},row["tapes"])["score"],row["score"])
