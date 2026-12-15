from unittest import TestCase
from transfer.cleared import Cleared,Persuaded,Uncertain
from transfer.lagbook import Link


class Account(TestCase):
    def test_prospective(self):
        actor=Cleared(4,2,2,1)
        actor.links=(Link(3.,.25,1,0,0,0),)
        x=(1,1,1,1)
        actor.step(x)
        self.assertFalse(actor.prefer_long())
        actor.learn(x)
        self.assertEqual(list(actor.dates.recent),[0.])
        actor.step(x)
        actor.learn(x)
        self.assertNotEqual(actor.dates.recent[-1],0.)

    def test_obeys_clock(self):
        for cls in (Cleared,Persuaded,Uncertain):
            actor=cls(4,2,2,1)
            x=(1,1,1,1)
            for _ in range(4):
                actor.step(x)
                actor.learn(x)
            actor.links=(Link(3.,.25,1,0,0,0),)
            actor.dates.recent.append(3.)
            self.assertEqual(actor.prefer_long(),cls is not Uncertain)
            actor.step(x)
            self.assertEqual(actor.last_decision.basis=="long",cls is not Uncertain)
            self.assertEqual(actor.last_decision.delayed,0. if cls is Uncertain else .25)
            self.assertEqual(abs(actor.pending[-1]),.96 if cls is Persuaded else .75)
            actor.learn(x)

    def test_position(self):
        from transfer.tide import Tide,PLAN
        from transfer.checkprice import address
        from transfer.station import Archive
        for task in ("flat","silent"):
            w=Tide(PLAN["namespace"],"short",0,task,"carry")
            memory=Archive(13,16)
            state=w.start
            for j in range(w.off+1):
                x=w.sensor(j,state,0)
                bits=tuple(2*z-1 for z in (*x[:w.v],*x[w.v+1:]))
                source=memory.address(bits)
                memory.past.appendleft(bits)
                for h in (0,1):
                    (lag,col,gate,pol),sign=address(w,h,task=="silent" and w.on<=j<w.off)
                    self.assertEqual(lag,w.delays[h])
                    self.assertEqual(bits[gate]==pol,bool(state[4*h]))
                    if not h or 0<w.duration[j]<=16:
                        self.assertEqual(sign*source[col],w.targets[j] if h else w.stream[j][0][0])
                state=w.advance(j,1,state)
