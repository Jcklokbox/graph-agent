from unittest import TestCase

from transfer.fading import Fitted, Joint, Continued, Temporal
from transfer.reprice import Discounted


class TestFading(TestCase):
    def test_exact_weighted_fit_only(self):
        rows = [Discounted(2), Fitted(2), Continued(2), Joint(2)]
        sequence = [(0,.3),(0,.2),(1,.9),(0,.1),(1,.8),(1,.9)]
        for a,y in sequence:
            for row in rows:
                if isinstance(row,(Fitted,Joint)):
                    row.fade()
                row.observe(a,y)
        old,rule,price,both = rows
        self.assertEqual(old.scores(),rule.scores())
        self.assertEqual(both.scores(),price.scores())
        self.assertNotEqual(old.scores(),price.scores())
        self.assertEqual(old.fit,price.fit)
        self.assertNotEqual(old.fit,rule.fit)
        self.assertEqual(rule.fit,both.fit)
        by_action=[[(.95**i,y-.5) for i,(a,y) in enumerate(reversed(sequence)) if a==j] for j in range(2)]
        energy=sum(sum(w*y for w,y in z)**2/(1+sum(w for w,_ in z)) for z in by_action)
        self.assertAlmostEqual(rule.fit,energy)
        self.assertEqual(rule.t,len(sequence))

    def test_both_sides_share_calendar(self):
        page = Temporal(2,Fitted)
        page.old = {(0,1):None}
        page.compare(0,.1,(),None)
        page.compare(1,.8,(),None)
        x,y = page.groups[0,1]
        self.assertEqual((x.t,y.t),(1,1))
        self.assertEqual((sum(x.count),sum(y.count)),(1,.95))
        self.assertEqual(y.mass[0],1.)
