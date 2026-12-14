import unittest
from copy import deepcopy
from random import Random

from transfer.closure import AllRows
from transfer.returnbook import ReturnBook,comparison
from transfer.together import Together,NoNext,OldCoin,JustNow,ShortBook


class Check(unittest.TestCase):
    def test_quiet_meter(self):
        from transfer.meter import metered
        from transfer.test_bargain import Mini
        w=Mini("test","short",-27,"straight","carry")
        row=w.external("x",{"x":Together})
        after=metered(w,"x",Together)
        self.assertEqual(row["tapes"],after["tapes"])
        self.assertEqual(row["score"],after["score"])

    def test_return(self):
        a=ReturnBook(2,2)
        words=[(+1,-1),(-1,-1),(+1,+1),(+1,-1)]
        for w in words[:-1]:
            a.quote(w)
            a.pay(int(w[0]<0),int(w[0]>0))
        a.quote(words[-1])
        self.assertEqual(a.pending[2:4],(0,frozenset(words[1:-1])))
        with self.assertRaises(ValueError):
            a.quote(words[-1])
        a.pay(1,.2)
        with self.assertRaises(ValueError):
            a.pay(0,.8)
        a.quote(words[-1])
        self.assertEqual(a.pending[2:4],(1,frozenset()))

    def test_utility_of_the_next_choice(self):
        history=[(p,a, (.3 if a==0 else (.95 if p==0 else .45)))
                 for _ in range(40) for p in (0,1) for a in (0,1)]
        static=[]
        for forward in (False,True):
            score,views=comparison(history,(.3,.7),0,forward)
            self.assertGreater(score,1.)
            static.append(views[1][0]>views[1][1])
        self.assertEqual(static,[False,True])

    def test_capacity(self):
        a=ReturnBook(8,2)
        for i in range(200):
            w=tuple(2*((i>>j)&1)-1 for j in range(8))
            a.quote(w)
            a.pay(i%2,(i%3)/2)
        self.assertEqual(len(a.cache),a.sites)
        self.assertEqual(len(a.recent),a.span)

    def test_identity_before_any_recurrence(self):
        a=Together(6,2,3,17)
        b=AllRows(6,2,3,17)
        x=(0,0,0,.5,0,0)
        for t in range(24):
            self.assertEqual(a.step(x),b.step(x))
            self.assertFalse(a.quote.active)
            u=tuple(((t+1)>>j)&1 for j in range(5))
            x=u[:3]+(.5,)+u[3:]
            a.learn(x)
            b.learn(x)

    def test_never_peek(self):
        # The current random coin is the same across cloned forks.
        g=Random(3197)
        for cls in (ShortBook,Together,NoNext,OldCoin,JustNow):
            model=cls(4,2,1,37)
            x=(1,.5,0,0)
            if cls is not ShortBook:
                self.assertEqual(model.history,AllRows.history)
            for i in range(148):
                z=deepcopy(model) if i==140 else None
                a=model.step(x)
                if z:
                    self.assertEqual(z.step(x),a)
                    self.assertEqual(z.quote,model.quote)
                self.assertIn(a,(0,1))
                x=(g.randrange(2),g.random(),0,i%2)
                model.learn(x)
