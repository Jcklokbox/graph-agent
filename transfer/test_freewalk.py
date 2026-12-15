from itertools import product
from types import SimpleNamespace
from unittest import TestCase

from transfer.freewalk import differences,forecasts,outstanding,recent
from transfer.invite import SIGNS


class FreewalkTest(TestCase):
    def test_price_carry(self):
        w=SimpleNamespace(delays=(3,11),
                          stream=[(1,0,1,1,1,1,0)]*25,
                          extra=[1]*25,cues=[1]*25,
                          price=lambda j:"same",later=lambda c,a:c)
        due=outstanding(w,[1]*25,20)
        self.assertEqual(due[:4],[74,74,74,50])
        w.stream[18]=(1,1,1,-1,1,1,0)
        due=outstanding(w,[1]*25,20)
        self.assertEqual(due[:4],[74,74,26,50])
        self.assertEqual(due[10],76)

    def test_unpaid(self):
        a={}
        b={}
        for p,k,u,c in product(SIGNS,repeat=4):
            val=int(p*k*c>0)
            opp=val^(p<0 and k!=u)
            a[p,k,u,c]=(val,val,val)
            b[p,k,u,c]=(opp,val,opp)
        s=differences(a,b,"positive")
        self.assertEqual(s["agree"]["n"],12)
        self.assertEqual(s["dispute"]["quick_both"],4)
        self.assertEqual(s["dispute"]["reach_switch"],0)
        with self.assertRaises(ValueError):
            differences(a,b,"same")

    def test_restore_unknown(self):
        rows=[((x,y),a,(a*x*y,1 if x==1 and y==1 else -1))
              for x,y,a in product(SIGNS,repeat=3)]*8
        p=recent(rows,2)
        self.assertEqual(forecasts(p,(1,-1),(1,None),(1,-1)),((-1,None),(1,-1)))
