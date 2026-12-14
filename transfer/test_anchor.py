import unittest

from transfer.anchor import AnchorRace, GroundRace
from transfer.notation import RewriteRace


def learner(kind):
    m = kind(3,2,2,13)
    m.pairs = ((((0,0),),((0,1),)),(((0,0),),((1,0),)),(((0,1),),((1,0),)))
    return m


class TestAnchor(unittest.TestCase):
    def test_partial_tie(self):
        w = learner(AnchorRace)
        self.assertEqual(w.read((0,1))[1],[False,False,True])
        self.assertEqual(w.read((0,0))[1],[True,True,False])
        self.assertEqual(w.read((1,0))[1],[False,False,False])
        self.assertEqual(w.read((1,1))[1],[False,False,False])

    def test_known_operands(self):
        w,v = learner(AnchorRace),learner(RewriteRace)
        for model in (w,v):
            model.last = {(0,0):0,(1,0):1}
        for key in ((0,0),(0,1),(1,0)):
            self.assertEqual(w.read(key)[1],v.read(key)[1])

    def test_charged_but_not_fit(self):
        w = learner(GroundRace)
        for t,key in enumerate(((0,0),(0,1),(1,0))):
            page,signs = w.read(key)
            w.record(key,page,signs,1,1)
            self.assertEqual(w.last[key],t)
            self.assertEqual(page.pooled.total,1 if t<2 else 2)
