import unittest
from transfer.crown import groups,Crown,Ordinal,CrownHold,OrdinalHold,RoleAccount
from transfer.race import Price
from transfer.stamp import Stamp


class CrownTests(unittest.TestCase):
    def test_assignment(self):
        a,b=Price(3),Price(3)
        self.assertIsNone(groups((a,b)))
        for r,arms in ((a,[.05,.95,.25]),(b,[.95,.05,.25])):
            for j,price in enumerate(arms):
                r.observe(j,price)
        self.assertEqual(groups((a,b)),((0,3,2),(3,1,2)))
        self.assertEqual(groups((a,b),True),((2,0,1),(0,2,1)))
        self.assertIsNone(groups((a,a)))

    def test_real_roles_after_orientation_change(self):
        r=RoleAccount(3,1)
        for phase in (0,1):
            for j in range(57 if phase==0 else 182):
                a=j%3
                bit=bool(j%2)
                y=.95 if a==bit^phase else .05
                r.observe([bit],a,y,True)
        w,rows=r.mapping
        self.assertEqual(rows,((0,3,2),(3,1,2)))
        self.assertEqual(w,0)
        self.assertEqual(r.roles.previous,rows[1][181%3])
        for bit in (0,1):
            quotes=r.quote([bit],True,True)
            self.assertEqual(max(range(3),key=quotes.__getitem__),bit^1)

    def test_abstention_is_unchanged(self):
        for method in (Crown,Ordinal,CrownHold,OrdinalHold):
            a=Stamp(4,3,1,21)
            b=method(4,3,1,21)
            x=(1,.5,0,0)
            for j in range(280):
                self.assertEqual(a.step(x),b.step(x))
                self.assertFalse(b.role_active)
                self.assertEqual(a.quote,b.quote)
                x=(1,.5,j%2,0)
                a.learn(x)
                b.learn(x)

    def test_quote_excludes_inaccessible_labels(self):
        r=RoleAccount(3,1)
        for j in range(78):
            a=j%3
            r.observe([j%2],a,.75 if a==j%2 else 0.,True)
        _,mapping=r.mapping
        self.assertEqual(mapping,((3,1,2),(0,3,2)))
        # Every reachable role pays .20 except for a high counteroffer
        # in column 0, available after a 3 only on the second side.
        r.roles.rates=lambda:([.2]*4,[[.2]*4 for _ in range(3)]+[[.9,.2,.2,.2]])
        r.slots[0].pooled.missed[:]=[0]*3
        r.roles.previous=2
        self.assertAlmostEqual(r.quote([0],True,True)[0],.2+.9*(.2+.9)/2)
