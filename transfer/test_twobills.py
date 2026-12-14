import unittest

from transfer.twobills import TwoBills,TwoImmediate


class TicketTests(unittest.TestCase):
    def test_paid_once_on_next_act(self):
        a=TwoBills(4,3,3,1)
        x=(0,1,1,.5)
        b=a.step(x)
        y=(1,0,0,.35)
        a.learn(y)
        p=a.pages[x[:3]].trial.pooled
        self.assertEqual(p.total,1)
        a.step(y)
        self.assertEqual(p.total,1)
        a.learn((0,0,0,1.))
        self.assertEqual(p.total,2)
        self.assertAlmostEqual(p.pay[b],.5+.675)

    def test_reindex_and_tail(self):
        for method in (TwoBills,TwoImmediate):
            a=method(4,2,3,2)
            x=(0,1,1,.5)
            for j in range(265):
                a.step(x)
                x=(1,0,j%2,(j%7)/6)
                a.learn(x)
                self.assertEqual(a.tick,j+1)
                self.assertEqual(sum(p.trial.pooled.total-1 for p in a.pages.values()),j)
                self.assertEqual(max(a.last.values()),j)
