import unittest

from transfer.challenge import _World, WAIT
from transfer.swap import Swap


def case(law,area="buzz",i=0):
    return Swap("unit:swap",area,i,"branch",law)


class SwapTests(unittest.TestCase):
    def test_all_ambiguities_and_no_prior_labels(self):
        for layout in ("drift","buzz"):
            for i in range(4):
                for pick in ("cue","display","wait"):
                    x,y=case("recall",layout,i),case("display",layout,i)
                    a,b=_World(x.actual),_World(y.actual)
                    x0,y0=x.frame(a.start(),a),y.frame(b.start(),b)
                    self.assertEqual(x0,y0)
                    self.assertEqual(x.vi,y.vi)
                    self.assertEqual(x.fork,y.fork)
                    t=x._trials[x.dispute]
                    for j in range(x.fork+1):
                        k=WAIT if j!=x.fork else {"cue":t.target,"display":t.echo,"wait":WAIT}[pick]
                        l=x.frame(a.step(k),a)
                        r=y.frame(b.step(k),b)
                        self.assertEqual(l[x.vi],r[x.vi])
                        self.assertEqual(l==r,j<x.fork or k==WAIT)
                    self.assertEqual(a.ready,pick=="cue")
                    self.assertEqual(b.ready,pick=="display")
                    self.assertEqual(a.i,b.i)
                    self.assertEqual(a.i,x.dispute)

    def test_price_bound(self):
        for law in ("recall","display"):
            w=case(law)
            # A full-information comparator is scoring logic only.
            choices=[]
            for t in w.actual:
                choices.extend([WAIT]*(1+len(t.transit)))
                choices.extend([t.target,t.target])
            physical=[w.commands.index(a) for a in choices]
            env=_World(w.actual)
            r=[env.step(a)[5] for a in choices]
            history=[physical,r]
            score=w.external(None,None,saved=history)["score"]
            for field in ("switch_claim","cold_conflict_collected","cold_aligned_collected","back_eight"):
                self.assertEqual(score[field],1)
            self.assertEqual(score["cold_gain"],.35)
            self.assertEqual(score["switch_cue"],int(law=="recall"))
            self.assertEqual(score["lag"],0)
            self.assertEqual(len(r),w._turns)
            history[1][10]=1.1
            with self.assertRaisesRegex(ValueError,"Bad paid history"):
                w.external(None,None,saved=history)
