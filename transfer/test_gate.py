import unittest
from itertools import product

from transfer.binding import Binding, BindingRace, JoinedRace
from transfer.gate import Gate, law_wants, translated, validate
from transfer.race import MixedRace, WideRace
from transfer.quotient import pack


class Probe:
    """Fixed paid command. No information from the world."""
    def __init__(self,action):
        self.action=action

    def step(self,x):
        return self.action

    def learn(self,y):
        return None


class TestGate(unittest.TestCase):
    def worlds(self,a="meter",axis="axis"):
        return {law:Gate("gate:test",a,8,axis,law) for law in ("LL","LF","FL","FF")}

    def test_only_one_disagreement(self):
        for f in (0,1):
            for n in (1,2):
                for words in product((0,1),repeat=n):
                    clash = law_wants("F",words,f)!=law_wants("L",words,f)
                    self.assertEqual(clash,words==(f,1-f))

    def test_agreement_prefix_and_first_untaught(self):
        for a in ("meter","coin","third"):
            worlds = self.worlds(a)
            for action in range(worlds["LL"].k):
                rows = {label:w.life(Probe(action)) for label,w in worlds.items()}
                self.assertEqual(len(validate(worlds,rows)),6)
                for law,w in worlds.items():
                    row = rows[law]
                    self.assertEqual(row,w.life(saved=row["tapes"]))
            with self.assertRaises(ValueError):
                row = rows["LL"]
                row["tapes"][0] = str(int(not action))+row["tapes"][0][1:]
                validate(worlds,rows)

    def test_wiring(self):
        f = lambda x: translated(x,(4,1,3,0,2),(0,1,0,0,1))
        self.assertEqual(len(set(map(f,product((0,1),repeat=5)))),32)
        w = self.worlds(axis="woven")["FL"]
        for i in range(8):
            self.assertEqual(pack(w.words[i,0])^pack(w.words[i,1]),31)

    def test_real_paid(self):
        w = self.worlds()["FL"]
        v = self.worlds(axis="woven")["FL"]
        for actor in (WideRace,MixedRace,JoinedRace,BindingRace):
            results = [world.life(actor(6,w.k,w.v,w.seed)) for world in (w,v)]
            self.assertEqual(*results)
            self.assertEqual(results[0],w.life(saved=results[0]["tapes"]))

    def test_rates_can_force_separation(self):
        g = Binding(2,1)
        for i in range(240):
            tag,action = i%2,(i//2)%2
            g.read(tag)
            g.learn(tag,[False],action,int(action==tag))
        self.assertIsNot(g.read(0),g.read(1))
        h = Binding(2,1)
        for i in range(240):
            tag,action = i%2,(i//2)%2
            h.read(tag)
            h.learn(tag,[False],action,int(action==1))
        self.assertIs(h.read(0),h.read(1))
