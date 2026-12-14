from unittest import TestCase

from transfer.cells import BySide, Mutual
from transfer.reprice import Discounted
from transfer.facets import READING
from transfer.sketch import Page


class CellsTest(TestCase):
    def test_return_addresses_price_the_old_departure(self):
        p = BySide(2,Discounted)
        z,o = p.ledgers
        self.assertEqual(p.compare(1,1.,((0,),),1), (0.,0.))
        self.assertIn(READING,p.old)
        self.assertEqual(p.compare(0,0.,((1,),),0), z.scores(()))
        self.assertEqual(z.all.mass,[0.,1.])
        self.assertEqual(o.all.mass,[1.,0.])
        self.assertNotIn((0,),z.windows)
        self.assertEqual(o.windows[0,][1].mass,[1.,0.])
        self.assertNotIn(READING,o.windows)

    def test_exact_common_fallback(self):
        a,b = BySide(3,Discounted), Page(3,Discounted)
        for j in range(90):
            step = (j%3, (j%5)/4, ((j%4,),((j+2)%7,)), None)
            self.assertEqual(a.compare(*step),b.compare(*step))
            self.assertEqual(a.advantage,b.advantage)

    def test_equal_fallback_without_a_split(self):
        a,b = Mutual(3,Discounted), BySide(3,Discounted)
        for j in range(90):
            step = (j%3, (j%5)/4, ((j%4,),((j+2)%7,)), None)
            self.assertEqual(a.compare(*step),b.compare(*step))
            self.assertEqual(a.advantage,b.advantage)

    def test_one_event_different_prices(self):
        table = Mutual(2,Discounted)
        # Repeatedly presented with an event that wants opposite actions
        # on the two sides. Score competitors before opening this bill.
        price = .5
        a = 0
        for j in range(128):
            reading = j%2
            happened = (j//2)%2
            choice = (j//4)%2
            table.compare(a,price,((0,),) if happened else (),reading)
            a,price = choice,float(choice == reading^happened)
        left,right = table.ledgers
        self.assertGreater(left.windows[0,][0].scores()[0], left.windows[0,][0].scores()[1])
        self.assertGreater(right.windows[0,][0].scores()[1], right.windows[0,][0].scores()[0])
        self.assertEqual(right.all.t+left.all.t,128)
