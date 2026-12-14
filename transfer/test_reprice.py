from unittest import TestCase

from transfer.aftermath import split_misses
from transfer.reprice import Align, Discounted, Reprice
from transfer.sketch import Row
from transfer.world import Mirror


class TestUpdate(TestCase):
    def test_paid_dormancy_discount_only(self):
        for gap in (0,10,30):
            old, revised = Row(2), Discounted(2)
            for ledger in (old,revised):
                for _ in range(5):
                    ledger.observe(0,.1)
                for _ in range(gap):
                    ledger.observe(1,.65)
            for a, b in zip(old.scores(), revised.scores(), strict=True):
                self.assertAlmostEqual(a, b)
            old.observe(0, .95)
            revised.observe(0, .95)
            self.assertEqual(old.fit, revised.fit)
            self.assertEqual(old.passive, revised.passive)
            self.assertAlmostEqual(revised.mass[0],5*.95**gap+1)
            if gap:
                self.assertGreater(revised.scores()[0],old.scores()[0])

    def test_two_slots(self):
        actor = Align(4,2,1)
        self.assertEqual(actor.prices([(0,1,.2)]),(.2,.2))
        self.assertEqual(actor.prices([(0,1,.01),(0,1,.3),(0,1,.1)]),(.01,.1))

    def test_exposure_partition_keeps_every_life(self):
        w = Mirror("price-tests","reed",0,"lure","free")
        tapes,score = w.play(Reprice)
        taken, before, after, no_bill = split_misses(w,dict(tapes=tapes, score=score))
        self.assertAlmostEqual(taken+before+after,100.)
        self.assertAlmostEqual(taken,score["post_use"])
        self.assertEqual(sum(r.all.t for (k,i),r in w.trials[0].pages.items() if not i),
                         sum(r.all.t for (k,i),r in w.trials[0].pages.items() if i))
