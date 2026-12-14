from copy import deepcopy
from unittest import TestCase

from transfer.cross import Cross
from transfer.race import MixedRace


def teacher(w):
    # Test oracle, not an eligible learner.
    class Answer:
        def __init__(self,*_):
            self.latest = {}
            self.lookup = {v:k for k,v in w.words.items()}
        def step(self,x):
            code,lane = self.lookup[x[:w.v]+x[w.v+1:]]
            if code in (0,1):
                self.latest[lane] = self.last = code
            if code==7:
                return w.actions[self.last if w.law=="recent" else self.latest[lane]]
            return 0
        def learn(self,y):
            pass
    return Answer


class Cases(TestCase):
    def test_oracle_and_corruption(self):
        for task in ("one","two"):
            for law in ("recent","own"):
                w=Cross("test-only","third",60,task,law)
                r=w.external("answer",{"answer":teacher(w)})
                for k in ("complete","correct","agree_bits","both_tags"):
                    self.assertEqual(r["score"][k],100)
                self.assertEqual(r["score"]["tag_flip"],100*int(law=="own"))
                self.assertEqual(w.external("answer",{},r["tapes"]),r)
                bad=deepcopy(r["tapes"])
                bad["edits"][0]["actual"]="x"
                with self.assertRaises(ValueError):
                    w.external("answer",{},bad)

    def test_copies_do_not_train_the_paid_actor(self):
        for task in ("one","two"):
            w=Cross("test-only","meter",60,task,"own")
            r=w.external("race",{"race":MixedRace})
            self.assertEqual(r["tapes"]["paid"],w.life(MixedRace(6,w.k,w.v,w.seed))["tapes"])
