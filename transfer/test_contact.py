from types import SimpleNamespace
import unittest
from transfer.circuit import Rule
from transfer.contact import intervene


class Intervention(unittest.TestCase):
    def test_only_one_edge(self):
        rules=((Rule(1,0,True,((2,1),)),),(Rule(-1,1,False,()),))
        q=SimpleNamespace(edges=rules)
        intervene(q,0,True)
        self.assertEqual(q.edges[0][0],Rule(-1,0,True,((2,1),)))
        self.assertEqual(q.edges[1],rules[1])
        intervene(q,1,False)
        self.assertFalse(q.edges[1])
        self.assertEqual(len(q.edges[0]),1)
        self.assertEqual(rules[0][0].sign,1)
