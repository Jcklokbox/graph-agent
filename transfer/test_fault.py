from random import Random
import unittest
from transfer.circuit import Window
from transfer.counted import Counts
from transfer.fault import Audit,LastFit,edited


class Labels(unittest.TestCase):
    def test_contradiction(self):
        rng=Random(27)
        def bit():
            return rng.choice((-1,1))
        data=[]
        for _ in range(128):
            x,y,z=bit(),bit(),bit()
            data.append(((x,y,z),bit(),(-y if z>0 else bit(),bit(),x)))
        i=max(k for k,row in enumerate(data) if row[0][2]>0)
        changed=edited(data,i,0)
        self.assertEqual(sum(a!=b for a,b in zip(data,changed,strict=True)),1)
        self.assertNotEqual(changed[i][2][0],data[i][2][0])
        self.assertEqual(changed[i][:2],data[i][:2])
        before=Window(data,1,1).links(0)
        self.assertEqual(len(before),1)
        self.assertFalse(Window(changed,1,1).links(0))
        self.assertEqual(before,Counts(changed,1,1).best(0))

    def test_preserved(self):
        class Small(Audit):
            count=1280
        w=Small("unit","short",-8,"inverted","carry")
        r=w.external("a",{"a":LastFit})
        self.assertEqual(w.result["exact_clean"]["moves"],r["tapes"][2][-8:])
