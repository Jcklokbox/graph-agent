import unittest

from transfer.binding import Dissent, Toll


class TestDissent(unittest.TestCase):
    def test_no_preference_when_law_is_unidentified(self):
        for kind in (Dissent,Toll):
            g=kind(2,2)
            # Two always co-occurring past contrasts.
            for j in range(160):
                bit,action,tag = j%2,(j//2)%2,(j//4)%2
                g.read(tag)
                g.learn(tag,[bit,bit],action,int(action==bit))
            self.assertIsNotNone(g.common.best)
            self.assertIsNotNone(g.own[0].best)
            for tag in range(2):
                self.assertIs(g.read(tag),g.common)
            # Only tag zero acquires contrary evidence.
            for j in range(8):
                g.read(1)
                g.learn(1,[0,1],0,1)
            self.assertIs(g.read(0),g.common)
            for j in range(4):
                g.read(0)
                g.learn(0,[0,1],0,0)
            self.assertIs(g.read(0),g.own[0])
            self.assertIs(g.read(1),g.common)

    def test_toll_is_conditional(self):
        g,h = Dissent(2,2),Toll(2,2)
        for p in (g,h):
            p.read(0)
            p.common.best,p.own[0].best = 1,0
            p.own[0].rows[1][0].active = -.1
        self.assertIs(g.read(0),g.own[0])
        self.assertIs(h.read(0),h.common)
