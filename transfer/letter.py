"""Store the message separately from the place at which it arrived.

Each present literal is a possible occasion to consult past messages.
Use realized pay and the actual command only. A complementary-pay
prediction competes against an arm bias, a passive reading and a
windfall independent of both. All are hypotheses, not labels. Lookup
uses bounded, packed histories. No duplicate physical transitions.
"""
from math import log

from transfer.form import PatternBook
from transfer.lagmark import LastMark
from transfer.returnbook import Quote,ReturnBook
from transfer.together import Together,ShortBook


def signed(mask,ones):
    return 2*(mask&ones).bit_count()-mask.bit_count()


class Letters(LastMark):
    """Contrast a proposed action-sign relation with three simpler effects.

    For signs a and z, q=(2*bill-1), measure sums of a*z*q. Compare
    the squared magnitude to the best of the a*q, z*q, q sums over
    exactly the same encounters. Half the difference divided by n+1
    is a screening score, not a calibrated confidence level. Search
    charge per current gate; the gates themselves may overlap.
    """
    control=True
    charge=True

    def __init__(self,d):
        super().__init__(d+1,2,d)
        self.actions=0
        self.adjust={}
        self.fee=log(len(self.ones)) if self.charge else 0.
        self.route=None

    def quotes(self,bits):
        if self.pending is not None:
            raise ValueError("Missing letter settlement")
        word=tuple(int(x>0) for x in bits)
        s=tuple(self.signals(word))
        self.history.appendleft(word)
        self.pending=s
        # One vote for each distinct raw condition, plus all visits.
        masks={self.full}
        for i,v in enumerate(word,-self.d):
            masks.add(self.ones[i] if v else self.ones[i]^self.seen[i])
        masks=sorted(masks)
        eligible=[(i,1 if z else -1,b,mask) for i,(z,b,mask) in
                  enumerate(zip(s,self.ones,self.seen,strict=True)) if z is not None and mask]
        # Binary fast path; keep fractional bills without discretizing.
        def total(m,b):
            score=signed(m,b)
            for adjustment,positions in self.adjust.items():
                score+=adjustment*signed(m&positions,b)
            return score
        vote=total if self.adjust else signed
        best=0.
        self.route=None
        for i,sign,z,seen in eligible:
            for gate in masks:
                mask=gate&seen
                count=mask.bit_count()
                if count<=2*self.fee:
                    continue
                # labels is the set of positive signs (a * paid_sign).
                value=vote(mask,~(self.labels^z))
                power=value*value-2*(count+1)*(self.fee+best)
                if power<=0:
                    continue
                base=0.
                if self.control:
                    paid=~(self.labels^self.actions)
                    base=max(vote(mask,self.labels)**2,vote(mask,paid)**2,
                             vote(mask,~(paid^z))**2)
                if power>base:
                    best=(value*value-base)/(2*(count+1))-self.fee
                    self.route=i,gate,count
                    premium=sign*value/(2*(count+1))
        if self.route is not None:
            return Quote((.5-premium,.5+premium),"letter",best,True)
        return None

    def pay(self,a,r):
        if self.pending is None or not 0<=r<=1:
            raise ValueError("Missing word or invalid reward")
        self.actions=((self.actions<<1)|a)&self.full
        self.adjust={v:(positions<<1)&self.full for v,positions in self.adjust.items()
                     if (positions<<1)&self.full}
        if 0<r<1:
            delta=abs(2*r-1)-1
            self.adjust[delta]=self.adjust.get(delta,0)|1
        self.pending=a,self.pending
        super().learn((0,)*self.d+(int(r>.5),))


class LetterBook(ReturnBook):
    source=Letters

    def __init__(self,d,n):
        super().__init__(d,n)
        self.letters=self.source(d)

    def quote(self,word):
        original=super().quote(word)
        return self.letters.quotes(word) or original

    def pay(self,a,r):
        self.letters.pay(a,r)
        super().pay(a,r)


class Read(Together):
    book_type=LetterBook


class Brief(ShortBook):
    book_type=LetterBook


class Ticks(Letters):
    latch=False


class Raw(Letters):
    control=False


class Free(Letters):
    charge=False


class Timed(Read):
    class book_type(LetterBook):
        source=Ticks


class Cheerful(Read):
    class book_type(LetterBook):
        source=Raw


class Untaxed(Read):
    class book_type(LetterBook):
        source=Free


class Sift(Read):
    class book_type(LetterBook,PatternBook):
        pass
