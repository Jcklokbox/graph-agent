from itertools import product
import unittest

from transfer.flip import Flip
from transfer.gate import validate
from transfer.notation import Markers, Rewrite, RewriteRace
from transfer.shelves import check_twins


class TestMapping(unittest.TestCase):
    def test_history(self):
        data = {}
        for task in ("straight","reverse"):
            worlds = {law:Flip("synthetic:maps","coin",6,task,law) for law in ("LL","LF","FL","FF")}
            rows = {}
            for law,w in worlds.items():
                row = rows[law] = w.life(RewriteRace(6,w.k,w.v,w.seed))
                self.assertEqual(w.life(saved=row["tapes"]),row)
                data[task,law] = w,row
            self.assertEqual(len(validate(worlds,rows)),6)
        for law in ("LL","LF","FL","FF"):
            u,r = data["straight",law]
            v,s = data["reverse",law]
            self.assertEqual(u.inputs,v.inputs)
            self.assertEqual(u.draws,v.draws)
            for t,(_,role,_) in u.queries.items():
                self.assertEqual(u.wants(t)!=v.wants(t),bool(role))
            self.assertGreater(check_twins(r["tapes"],s["tapes"]),next(t for t,q in u.queries.items() if q[1]))

    def test_transfer_the_contrast_not_the_command(self):
        for kind in (Markers,Rewrite):
            g=kind(2,2)
            for _ in range(12):
                for tag,bit,action in product(range(2),repeat=3):
                    g.read(tag)
                    g.learn(tag,[bit,bit],action,int(action==(bit^tag)))
            # Both readings agree on every example at address 1.
            # Only the second reading is correct at address 0.
            for _ in range(4):
                for bit,action in product(range(2),repeat=2):
                    g.read(0)
                    g.learn(0,[1-bit,bit],action,int(action==bit))
            self.assertEqual(g.own[1].best,0)
            a,b = g.read(0),g.read(1)
            self.assertEqual((a.best,b.best),(1,1))
            self.assertEqual(g.own[1].best,0)
            self.assertGreater(a.quote([0,1])[1],.8)
            self.assertGreater(b.quote([0,1])[0],.8)
