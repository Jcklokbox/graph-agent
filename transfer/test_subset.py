from itertools import product
import unittest

from transfer.fragments import fits,predict,reading
from transfer.subset import complete,tables


class Test(unittest.TestCase):
    def test_joint(self):
        x=[((a,b),s,(b,)) for a,b in ((1,-1),(-1,1),(-1,-1)) for s in (-1,1)]*100
        raw=fits(x,2)[0]
        both=complete(raw)
        table=tables(x,2)[0]
        asked=reading((1,1,-1))
        self.assertIsNone(predict(raw,asked))
        self.assertEqual(predict(both,asked),1)
        self.assertEqual(predict(table,asked),1)
        for r in (both,table):
            for inputs,command,y in x:
                self.assertEqual(predict(r,reading((*inputs,command))),y[0])

    def test_two_witnesses(self):
        # Agreeing aliases do not identify a single winner.
        r=((1,-1),(2,1),(4,-1),(8,1),(16,1))
        self.assertEqual(complete(r),r[:4])
        self.assertIsNone(predict(complete(r),reading((1,-1,-1))))
        partial=((1,-1),(4,1))
        self.assertEqual(complete(partial),partial)

    def test_partial_product(self):
        data=[]
        for a,b,c,d,s in product((-1,1),repeat=5):
            data.extend([((a,b,c,d),s,(b*c*s if a>0 else v,-d)) for v in (-1,1)]*16)
        r=tables(data,4)
        for x,s,y in data:
            word=reading((*x,s))
            self.assertEqual(predict(r[0],word),y[0] if x[0]>0 else None)
            self.assertEqual(predict(r[1],word),y[1])
        self.assertEqual(tables(data,3)[0],())
