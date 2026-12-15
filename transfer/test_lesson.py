"""Artificial alignment and exact algebra, not training runs."""
from copy import deepcopy
from itertools import product
from unittest import TestCase

from transfer.invite import CHANGES
from transfer.joint import Term
from transfer.lesson import Lesson,relative
from transfer.limited import Restricted


class Check(TestCase):
    def test_clone(self):
        q=Term(1,.2,3,0,1,1,3,1,-.2)
        r=Term(1,.3,7,2,3,1,1,1,.3)
        z=deepcopy(Restricted(q,r,(-1,)))
        self.assertEqual(z.column,0)
        self.assertEqual(z.quote((1,1,1,1)),.2)
        self.assertEqual(z.quote((1,1,-1,1)),-.2)
        self.assertEqual(z.quote((-1,1,1,1)),.2)
        self.assertEqual(z.quote((1,-1,1,1)),0.)

    def test_oracle(self):
        w=object.__new__(Lesson)
        for prior,law in product((-1,1),("add","cross","local")):
            w.prior,w.law=prior,law
            for row in CHANGES:
                p,k,z,t,d=row
                v=z if d else t
                flips=law=="cross" or law=="local" and k*v==prior
                sign=-1 if flips else 1
                taken=max(cmd*(26*v+24*k*sign) for cmd in (-1,1))
                self.assertEqual(w.best(row),p if taken>26 else -p)
                self.assertEqual(relative(row),k*v)
