from itertools import product
from unittest import TestCase

from transfer.affine import Parity
from transfer.transplant import hypothetical


class ParityTest(TestCase):
    def test_joint(self):
        p=Parity(3)
        signs=(-1,1)
        examples=list(product(signs,repeat=4))
        for x,y,z,a in examples:
            p.add((x,y,z),a,(x*y*a,-z,1 if a==1 and x==1 else -1))
        self.assertEqual(len(p.basis),5)
        for x,y,z,a in examples:
            self.assertEqual([p.predict((x,y,z),a,j) for j in range(3)],[x*y*a,-z,None])

    def test_unknown(self):
        p=Parity(2)
        p.add((1,-1),1,(-1,-1))
        self.assertIsNone(p.predict((1,1),1,0))
        self.assertIsNone(p.predict((1,-1),-1,0))
        self.assertEqual(p.predict((1,-1),1,0),-1)
        with self.assertRaises(ValueError):
            p.add((1,-1),0,(-1,-1))
        with self.assertRaises(ValueError):
            p.add((1,-1),1,(None,1))

    def test_function_and_coin(self):
        class Actor:
            bonus=.75
            links=()
            pending=(1,-1),1,None,0
            cache={"previous":1}

            def next_price(self,a,b):
                self.cache[0]=(a,b)
                assert a[0]==1 and b[0]==-1
                return a[1]-b[1]

            def gain(self,bits):
                return self.next_price(bits,(-1,1))

        p=Actor()
        self.assertEqual(hypothetical(p,1,(1,-1),.50),1)
        self.assertEqual(hypothetical(p,1,(-1,1),.50),0)
        self.assertEqual(hypothetical(p,1,(1,-1),.90),0)
        self.assertEqual(p.cache,{"previous":1})
