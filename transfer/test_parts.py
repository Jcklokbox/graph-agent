import unittest

from transfer.parts import CurrentMarker, LocalPast, BeforeReading
from transfer.weave import Weave, SeparateVisits
from transfer.grove import Grove
from transfer.sequence import Site


class TestParts(unittest.TestCase):
    def test_same_choice_when_unmarked(self):
        actors=[m(6,3,3,9) for m in (Weave, SeparateVisits, CurrentMarker, LocalPast, BeforeReading)]
        for j in range(300):
            obs=(0,1,0,(j%7)/6,0,1)
            self.assertEqual(len(set(a.step(obs) for a in actors)),1)
            for a in actors:
                a.learn(obs)

    def test_factor_endpoints_match_originals(self):
        class Both(CurrentMarker):
            future_marker="expect"
        class Neither(CurrentMarker):
            connected=False
        w=Grove("synthetic:compare","scale",1,"stream","joint")
        for m,n in ((Weave,Both),(SeparateVisits,Neither)):
            self.assertEqual(w.external("x",{"x":m}),w.external("x",{"x":n}))

    def test_which_order_of_expectations(self):
        for method in (CurrentMarker,LocalPast,BeforeReading):
            actor=method(6,3,4,11)
            actor.pairs=((1,2),)
            p=actor.account("synthetic")
            p.trial.best=0
            p.slots=(Site(3),Site(3))
            p.plain.previous=1
            for i,row in enumerate(p.slots):
                row.previous=1
                rich=[.05,.05,.25]
                rich[i]=.95
                low=[.45,.45,.25]
                row.rates=lambda r=rich,g=low:(g,[g,g,r])
            value=p.quote([0],actor.connected,True)
            self.assertAlmostEqual(value[2],.25+.9*(.50 if method is BeforeReading else .95))
