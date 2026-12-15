"""Information from observed bills only; include impossible outcomes."""
from unittest import TestCase
from transfer.privilege import correctness,update


class ReaderTest(TestCase):
    def test_payments(self):
        self.assertEqual(update([1,1,1],[0,48,100],1),[0,48,100])
        self.assertEqual(update([0,48,100],[0,48,100],0),[0,48*52,0])
        with self.assertRaises(ValueError):
            update([0,1,0],[50,0,100],1)
        with self.assertRaises(ValueError):
            update([1,1],[10],1)

    def test_vote(self):
        self.assertEqual(correctness([1,1,2],[1,1,-1],-1),.5)
        self.assertEqual(correctness([1,1,3],[1,1,-1],-1),1)
        self.assertEqual(correctness([1,1,1],[1,1,-1],-1),0)
