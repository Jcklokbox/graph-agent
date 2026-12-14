import unittest

from transfer.witness import historical,index


class Witness(unittest.TestCase):
    def test_evidence(self):
        r,entries,q=historical()
        self.assertEqual(len(entries),384)
        self.assertEqual(len(q["data"]),16)
        h=list(entries.values())
        h[0],h[-1]=h[-1],h[0]
        with self.assertRaises(ValueError):
            index(r,h)
        with self.assertRaises(ValueError):
            index(r,h[:-1])
