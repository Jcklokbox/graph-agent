from unittest import TestCase
from transfer.chime import Chime,readout,ROLES
from transfer.station import Archive


class Fixed:
    def __init__(self,n,a,v,seed):
        self.history=Archive(n-1,16)
        self.v=v

    def step(self,x):
        self.history.past.appendleft(tuple(2*k-1 for k in (*x[:self.v],*x[self.v+1:])))
        return 0

    def learn(self,y):
        pass


class Same(TestCase):
    def test_all_modes(self):
        for rhythm in ("free","beat"):
            images=[]
            for mode in ROLES:
                w=Chime("stub:messages","short",0,rhythm+"_"+mode,"carry")
                images.append([w.sensor(j,w.start,1) for j in range(w.on,w.off)])
                questions=w.questions()
                self.assertEqual(len(questions),8)
                ideal=[]
                for j,h in sorted(questions.items()):
                    actual=int((w.targets[j] if h else w.stream[j][0][0])>0)
                    visible=actual^int(not h and mode in ("now","both"))
                    stored=actual^int(h and mode in ("then","both"))
                    ideal.append((j,h,actual,visible,stored,actual))
                scores=readout(w,ideal)
                self.assertEqual(scores["now_joint"],100)
                self.assertEqual(scores["then_joint"],100)
            self.assertTrue(all(images[0]==q for q in images))

    def test_no_use(self):
        w=Chime("stub:messages","long",0,"beat_both","carry")
        r=w.external("fixed",{"fixed":Fixed})
        self.assertEqual(r["extra"]["now_joint"],0)
        self.assertEqual(r["extra"]["then_linked"],0)
        self.assertEqual(r["score"],w.external("fixed",{},r["tapes"])["score"])
