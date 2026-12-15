"""Fit a simultaneous binary linear forecast; no supplied dependencies.

Each elimination row is an integer of input bits and a packed vector
of all next observed bits. The constant feature allows inversion.
Destinations not affine on the training examples are left unknown.
"""
class Parity:
    def __init__(self,width):
        self.d=width
        self.basis={}
        self.failed=0

    def encode(self,x,a):
        if len(x)!=self.d or any(z not in (-1,1) for z in (*x,a)):
            raise ValueError("Only observed signs")
        return (1<<(self.d+1))|((a>0)<<self.d)|sum((v>0)<<i for i,v in enumerate(x))

    def reduce(self,u,y=0):
        while u:
            k=u.bit_length()-1
            if k not in self.basis:
                break
            row,z=self.basis[k]
            u,y=u^row,y^z
        return u,y

    def add(self,x,a,y):
        if len(y)!=self.d or any(z not in (-1,1) for z in y):
            raise ValueError("Only observed signs")
        r,v=self.reduce(self.encode(x,a),sum((z>0)<<i for i,z in enumerate(y)))
        if r:
            self.basis[r.bit_length()-1]=(r,v)
        else:
            self.failed|=v

    def predict(self,x,a,j):
        r,v=self.reduce(self.encode(x,a))
        if r or self.failed>>j&1:
            return None
        return 1 if (v>>j)&1 else -1
