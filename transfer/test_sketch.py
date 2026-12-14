from math import isclose
from unittest import TestCase

from transfer.sketch import Row, Sketch, Total
from transfer.world import Mirror


class TestSketch(TestCase):
    def test_running_fit_matches_closed_form(self):
        r = Row(3)
        for a, y in ((1,.5), (1,.9), (0,.8), (2,.1), (2,.2)):
            r.observe(a,y)
            self.assertTrue(isclose(r.fit, sum(s*s/(n+1) for s,n in zip(r.sum,r.count,strict=True))))
            self.assertTrue(isclose(r.passive, sum(r.sum)**2/(sum(r.count)+1),abs_tol=1e-14))
        self.assertEqual(r.last,[3,2,5])

    def test_distinct_alignment_assumptions(self):
        trip = [(0,1,.6),(1,0,.8),(2,0,.3)]
        self.assertAlmostEqual(Sketch.price(trip),.8)
        self.assertAlmostEqual(Total.price(trip),.7)

    def test_paid_replay_and_probe_isolation(self):
        for factory in (Sketch, Total):
            a = Mirror("table-tests","clay",0,"lure","joint")
            b = Mirror("table-tests","clay",0,"lure","joint")
            self.assertEqual(a.play(factory), b.play(factory, probe=True))
            for agent in a.trials:
                self.assertEqual(agent.events,a.field.total)
                self.assertLessEqual(sum(book.all.t for book in agent.pages.values()),agent.events)
