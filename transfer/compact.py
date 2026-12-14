"""Never pay for the same comparison twice before it diverges.

Lossless within-learner factoring. Equivalence means exactly the same
sequence of signs (possibly inverted) so far, or the same delayed bills
for this account. No compression by hoped-for statistical similarity.
A later disagreement splits the equivalence class before the update.
The number of hypotheses used for the original fees never changes.
"""
from copy import copy,deepcopy
from math import log

from transfer.bearer import Accounts,Bearer,Carrier
from transfer.crown import RoleAccount
from transfer.race import Page,Price
from transfer.stamp import Letter


def duplicate(row):
    # Scalar fields remain immutable. Never share mutable counts across a split.
    new=copy(row)
    new.n=row.n.copy()
    new.pay=row.pay.copy()
    return new


class Signs(Page):
    def __init__(self,n,count):
        self.pooled=Price(n)
        self.fee=log(max(1,count))
        self.best=None
        self.polarity=None
        if count:
            pair=(Price(n),Price(n))
            self.rows=[pair]*count
            self.groups=[(1<<count)-1]
        else:
            self.rows=[]
            self.groups=[]

    def assign(self,columns,pair):
        while columns:
            bit=columns & -columns
            self.rows[bit.bit_length()-1]=pair
            columns^=bit

    def equivalent(self,index):
        column=1<<index
        return next(mask for mask in self.groups if mask & column)

    def learn(self,signs,a,pay):
        if len(signs)!=len(self.rows):
            raise ValueError("Wrong column count")
        self.pooled.observe(a,pay)
        hot=sum(1<<i for i,b in enumerate(signs) if b)
        if self.polarity is None:
            self.polarity=hot
            self.assign(hot,self.rows[0][::-1] if self.rows else ())
        hot^=self.polarity
        groups=[]
        for mask in self.groups:
            pos=mask & hot
            neg=mask ^ pos
            if pos and neg:
                # Keep the earlier column, duplicate only the other part.
                bit=mask & -mask
                source=self.rows[bit.bit_length()-1]
                if self.polarity & bit:
                    source=source[::-1]
                fresh=tuple(map(duplicate,source))
                rest=pos if bit & neg else neg
                self.assign(rest & ~self.polarity,fresh)
                self.assign(rest & self.polarity,fresh[::-1])
                groups.extend((pos,neg))
            else:
                groups.append(mask)
        if len(groups)!=len(self.groups):
            self.groups=sorted(groups,key=lambda mask:mask & -mask)
        best,lead=None,self.fee
        # Ascending first representative: preserve the original tie convention.
        for mask in self.groups:
            i=(mask & -mask).bit_length()-1
            u,v=self.rows[i]
            (v if signs[i] else u).observe(a,pay)
            gain=u.active+v.active-max(self.pooled.active,u.passive+v.passive)
            if gain>lead+1e-12:
                best,lead=i,gain
        self.best=best


class CombinedBills(Letter):
    """Before updating, copy only the delayed accounts whose bills now differ."""
    def settle(self,choices,bits,a):
        groups={}
        for word in tuple(self.ledger):
            if word not in choices:
                del self.ledger[word]
                continue
            before=self.ledger[word]
            sub=groups.setdefault(before,{})
            bill=choices[word]
            if bill not in sub:
                sub[bill]=deepcopy(before) if sub else before
            self.ledger[word]=sub[bill]
        for sub in groups.values():
            for bill,account in sub.items():
                account.observe(bits,a,bill,True)

    def first(self,choices):
        # The immediate account is always the first key. Its identity
        # must stay stable for the receiver's forward reference.
        self.ledger=dict.fromkeys(choices,self.ledger[None])


class CheapRole(RoleAccount):
    page=Signs


class Folded(Accounts):
    letter=CombinedBills


class FoldedBearer(Bearer):
    guide_type=Folded
    factory=CheapRole


class FoldedCarrier(Carrier):
    guide_type=Folded
    factory=CheapRole
