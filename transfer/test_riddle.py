import unittest

from transfer.riddle import path,prepare,Audited
from transfer.market import Market


class Riddle(unittest.TestCase):
    def test_read(self):
        w=Market("unit", "rain",-3,"later","recall")
        w.events=[e for e in w.events if w.cut-5<=e[0]]
        w.events=w.events[:60]
        r=w.external("x",{"x":Audited})
        tape=r["tapes"]
        actor,start,u,v,before=prepare(w,tape)
        z=actor.guide.now
        for s in (False,True,False):
            actions,_,_=path(w,actor,tape[1][start-1],u,v,before,s)
            for r in ("count","edges","rhythm"):
                moves,_,_=path(w,actor,tape[1][start-1],u,v,before,s,rank=r)
                self.assertEqual(moves[:-1],actions[:-1])
            if not s:
                self.assertEqual(actions,tape[0][start:w.fork+1])
        self.assertEqual(z,actor.guide.now)
        tape[1][0]=0.
        with self.assertRaises(ValueError):
            prepare(w,tape)
