from itertools import product
from unittest import TestCase

from transfer.renovate import Renovate,PLAN,compare
from transfer.switchboard import CASES,source


class RenovationTest(TestCase):
    def test_either_direction(self):
        for task,law in product(("passive","active"),("positive","negative","same")):
            def case(suffix):
                w=Renovate("synthetic","short",0,task,law+suffix)
                j=w.tickets[384]
                self.assertEqual(w.motion(j,-1,-1)==1,(task=="active")^(suffix=="_turn"))
                self.assertEqual(w.motion(w.change-1,-1,-1)==1,task=="active")
                _,_,_,_,z,t,d=w.stream[j]
                answers="".join(str(int(p*(z if d else t)*source(law,k,u,w.motion(j,c,p))>0))
                                for _,p,k,u,c in CASES)
                self.assertTrue(all(not (r and b) for r,b,*_ in w.stream[w.change:j]))
                self.assertEqual(w.price(j),law)
                return w,["1"*w.count,"0"*w.count,answers[:0],answers]
            w,x=case("_stay")
            v,y=case("_turn")
            n=4 if law!="same" else 0
            self.assertEqual(compare(w,v,x,y)[1:],[n,n,0,16-n])
            y[0]="0"+y[0][1:]
            with self.assertRaises(ValueError):
                compare(w,v,x,y)
