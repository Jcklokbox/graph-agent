import unittest
from copy import deepcopy
from itertools import product

from transfer.sequence import Flat, Here, There, Path
from transfer.yoke import Yoke
from transfer.orchard import Orchard, gaps


class TestYoke(unittest.TestCase):
    def world(self,area):
        return Yoke("unit:yoke",area,7,"pulse","paired")

    def test_registered_pair(self):
        for area,cls in product(("meter","coin","third"),(Flat,Here,There,Path)):
            w=self.world(area)
            r=w.external("unit",{"unit":cls})
            self.assertEqual(r,w.external("unit",{},saved=r["tapes"]))
            old=Orchard("unit:yoke",area,7,"release","same")
            self.assertEqual(r["tapes"]["livefree"][:2],old.life(cls(6,w.k,w.v,w.seed))["tapes"])
            self.assertEqual(r["score"]["turns"],6*len(w.draws))
            if area=="meter":
                self.assertEqual(r["score"]["signal"],50)
                self.assertEqual(r["score"]["delivered"],100)
            self.assertGreaterEqual(r["score"]["delivered"],r["score"]["first_change"])

    def test_changed_pulse_rejected(self):
        w=self.world("meter")
        z=w.external("unit",{"unit":There})["tapes"]
        edited=deepcopy(z)
        prefix=edited["liveHH"][0]
        j=w.sites[w.j]
        edited["liveHH"][0]=prefix[:j]+str(w.c)+prefix[j+1:]
        with self.assertRaises(ValueError):
            w.external("unit",{},saved=edited)
        edited=deepcopy(z)
        edited["copyfree"][1]="00"+edited["copyfree"][1][2:]
        with self.assertRaises(ValueError):
            w.external("unit",{},saved=edited)

    def test_even_horizon(self):
        w=self.world("third")
        p=w.before
        for n in (2,4,18):
            later=[w.h]*(n-1)
            self.assertGreater(gaps(p,w.h,[w.h]+later)[0],0)
            self.assertEqual(gaps(p,w.h,[w.c]+later)[0],0)
