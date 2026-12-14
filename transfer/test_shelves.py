from copy import deepcopy
from unittest import TestCase

from transfer.race import Price, Race, MixedRace
from transfer.shelves import Shelves, check_twins


class Shelving(TestCase):
    def test_no_advance_disclosure(self):
        for area in ("meter","coin","third"):
            a,b = [Shelves("test-only",area,101,"one",r) for r in ("recent","own")]
            self.assertEqual(a.inputs,b.inputs)
            self.assertEqual(a.v,b.v)
            self.assertEqual(a.draws,b.draws)
            self.assertEqual(a.queries,b.queries)
            self.assertEqual(a.actions,b.actions)
            self.assertEqual(a.seed,b.seed)
            tapes = []
            for world in (a,b):
                row = world.external("raw",{"raw":Race})
                tapes.append(row["tapes"])
                paid = world.external("raw",{},saved=row["tapes"])
                self.assertEqual(row["score"],paid["score"])
            self.assertGreater(check_twins(*tapes),0)
            bad = deepcopy(tapes[0])
            bad[0] = ("0" if bad[0][0]!="0" else "1")+bad[0][1:]
            with self.assertRaises(ValueError):
                check_twins(bad,tapes[1])
            bad = deepcopy(tapes[0])
            bad[1] = "x"+bad[1][1:]
            with self.assertRaises(ValueError):
                a.life(saved=bad)

    def test_one_earlier_color_changes_the_desired_command(self):
        w = Shelves("test-only","meter",23,"two","own")
        self.assertTrue(any(x!=y for _,_,x,y in w.queries.values()))
        for t,(_,ask,now,own) in w.queries.items():
            event = max(i for i in range(t) if w.inputs[i] in (w.words[0,ask],w.words[1,ask]))
            self.assertEqual(w.inputs[event],w.words[own,ask])
            if now!=own:
                self.assertTrue(any(w.inputs[j]==w.words[now,1-ask] for j in range(event+1,t)))

    def test_fixed_cost_reindex(self):
        agent = MixedRace(3,2,2,87)
        for j in range(135):
            word = (j&1,(j>>1)&1,.5)
            a = agent.step(word)
            self.assertIn(a,(0,1))
            agent.learn(word)
        self.assertEqual(agent.tick,135)
        self.assertIsNone(agent.prefix)
        self.assertEqual(sum(p.pooled.total-1 for p in agent.pages.values()),135)

    def test_only_the_bought_value_moves(self):
        row = Price(3)
        row.observe(1,1)
        self.assertEqual(row.values(),[.5,.75,.5])
