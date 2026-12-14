import unittest

from graph_agent.revisit import _Claim
from transfer.form import Formed,Lean,Address,Matched,Hard,FlatKey,PatternBook,projection,Relation
from transfer.test_bargain import Mini


class Check(unittest.TestCase):
    def test_no_anchor(self):
        rows=[(1,1),(1,-1),(-1,-1),(-1,1)]*16
        self.assertIsNone(projection(rows))
        rows=[(1,(1 if i%2 else -1),*w) for i,w in enumerate(rows)]
        self.assertEqual(projection(rows),(0,1))

    def test_pair_context(self):
        rows=[(1,1),(1,-1),(-1,-1),(-1,1)]*16
        data=[(1 if i%2 else -1,1 if i%4==1 else -1,*w) for i,w in enumerate(rows)]
        self.assertIn(1,projection(data))
        self.assertNotIn(1,projection(data,False))

    def test_relations(self):
        row=_Claim(2)
        a=Relation(row,1)
        b=Relation(row,-1)
        a.visit(1,1,.95)
        self.assertEqual(a.rate(1),b.rate(0))
        self.assertGreater(a.rate(1),b.rate(1))
        self.assertEqual(a.missed,b.missed[::-1])

    def test_context_does_not_erase_raw_forecasts(self):
        b=PatternBook(3,2)
        for i in range(19):
            b.quote((1,i%2*2-1,1 if i%4 in (1,2) else -1))
            self.assertEqual(len(b.rows),8)
            b.pay(i%2,.4)
        self.assertIsNotNone(b.subset)
        self.assertNotIn(2,b.subset)
        self.assertGreater(sum(b.targets[2].trials),0)

    def test_read_only_forks(self):
        for actor in (Formed,Lean,Address,Matched,Hard,FlatKey):
            w=Mini("test","long",-8,"inverted","trick")
            entry=w.external("x",{"x":actor})
            self.assertEqual(w.external("x",{},entry["tapes"])["score"],entry["score"])

    def test_mixed_keys(self):
        from transfer.returnbook import ReturnBook
        b=ReturnBook(2,2)
        site=(1,1)
        for i in range(12):
            b.quote(site)
            b.pay(i%2,int(i>5))
            b.recent.append((((0,1),) if i%2 else (-1,-1),1))
        labels={m for a,r,p,seen,t in b.cache[site].past if seen for m in seen}
        self.assertEqual(labels,{((0,1),),(-1,-1)})
