import unittest
from transfer.induct import Offers
from transfer.reply import Reply,LocalReply,LastReply

class ReplyTests(unittest.TestCase):
    def actor(self,method):
        u,v,one,two=(0,0),(0,1),(1,0),(1,1)
        p=method(3,2,2)
        p.prefix=None
        p.pairs=((u,v),)
        d=Offers(2,1)
        for t in range(20):
            for b in (True,False):
                for a in (0,1):
                    d.observe([b],a,1.*(a==b),.5)
        p.pages[u]=d
        for key,common in ((one,False),(two,True)):
            r=p.pages[key]=Offers(2,1)
            for _ in range(8):
                for a in (0,1):
                    r.observe([common],a,.35,float(a==common))
        p.last={u:1,v:0}
        p.tick=2
        return p,u,v,one,two

    def test_real_second_receipt_only(self):
        for method in (Reply,LocalReply,LastReply):
            for y in (.10,1.):
                p,u,v,one,two=self.actor(method)
                self.assertEqual(p.step((*one,.5)),1)
                self.assertTrue(p.directed)
                p.learn((*v,.35))
                self.assertFalse(p.opinions)
                p.step((*v,.35))
                self.assertFalse(p.opinions)
                p.learn((*two,y))
                self.assertEqual(len(p.opinions),1)
                self.assertEqual(next(iter(p.opinions.values()))>0,y>.5)
                p.step((*two,y))
                self.assertTrue(p.imported)
                self.assertEqual(p.blocked,method is not LocalReply and y<.5)
                self.assertEqual(p.directed,not p.blocked)
