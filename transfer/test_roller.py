from collections import deque
from random import Random
from time import process_time
from unittest import TestCase

from transfer.roller import fast,tables


def history(d,n,number):
    q=Random(number)
    sample=lambda:2*q.randrange(2)-1
    frames=deque()
    for i in range(n):
        row=tuple(sample() for _ in range(d))
        a=sample()
        x=tuple(sample() if number%4!=0 else q.choice(row) for _ in row)
        if number%3 and d>=4:
            x=(row[-1],1,row[0]*a,row[1] if row[2]==1 else -1,*x[4:])
        if number%5==1:
            x=tuple(z if q.randrange(9) else -z for z in x)
        frames.append((row,a,x))
    return frames


class Same(TestCase):
    def test_masks(self):
        for i,n in enumerate((7,64,96,127,227,341,512,1023,1024)):
            for d in (1,4,7):
                frames=history(d,n,i)
                for k in (1,3,4):
                    self.assertEqual(fast(frames,k),tables(frames,k))
        frames=history(13,1024,2)
        self.assertEqual(fast(frames,4),tables(frames,4))


if __name__=="__main__":
    for d in (3,9,13,16):
        for i in (2,3,16):
            data=history(d,1024,i)
            first=process_time();old=tables(data,4);mid=process_time()
            new=fast(data,4);end=process_time()
            assert old==new
            print(d,i,round((mid-first)*1000,1),round((end-mid)*1000,1))
