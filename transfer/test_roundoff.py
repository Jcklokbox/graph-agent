"""Only exact duplicate designs qualify; the presence of a rule is not enough."""
from unittest import TestCase
from transfer.joint import Term
from transfer.reassign import Transfer
from transfer.roundoff import signed


class DuplicateTest(TestCase):
    def test_only_at_joint(self):
        import numpy as np
        x=np.array([(1,1,-1,1),(-1,1,-1,-1),(-1,1,1,1)],float)
        rows=(x,np.ones(3),np.zeros(3))
        term=Term(0,.2,0,0,1,1,3,1,-.2)
        other=Transfer(0,.2,0,0,1,1,3,1,.2,2)
        self.assertTrue(np.array_equal(signed(rows,(term,)),signed(rows,(other,))))
        x[1,3]=1.
        self.assertFalse(np.array_equal(signed(rows,(term,)),signed(rows,(other,))))
