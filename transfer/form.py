"""A candidate lossy *address*, not a command table.

Keep the complete signs for the projected price bank, delay estimates
and future forecasts. Only alias the keys on the small return ledger.
Never conclude from a predictable sign that it is necessarily useful,
or from a fair sign that it is necessarily irrelevant.
"""
from collections import deque
from math import log

from graph_agent.revisit import _Claim
from graph_agent.routes import log_marginal,split
from transfer.returnbook import ReturnBook
from transfer.together import Together,ShortBook


class Relation:
    """A competing forecast: only equality between command and sign matters."""
    def __init__(self,row,x):
        self.row=row
        self.flag=int(x>0)

    @property
    def missed(self):
        return [self.row.missed[j^self.flag] for j in (0,1)]

    def rate(self,a):
        return self.row.rate(a^self.flag)

    def visit(self,a,r,retention):
        self.row.visit(a^self.flag,r,retention)


def projection(rows,weak=True,extra=None):
    """Choose frequent addresses by compression of the raw history.

    One stationary bias or flip rate may already save many bits vs
    fair signs. A less striking contrast may be worth keeping in the
    context of a strongly recurrent sign, even if not on its own.
    Without an anchor keep the exact key. All choices are tentative.
    """
    n=len(rows)
    words=tuple(sum((x>0)<<j for j,x in enumerate(column)) for column in zip(*rows,strict=True))
    fee=log(1+len(words))
    def gain(count,total):
        return log_marginal(count,total)+total*log(2)
    def score(w):
        changes=((w^(w>>1))&((1<<(n-1))-1)).bit_count()
        q=max(gain(w.bit_count(),n),gain(changes,n-1))
        return max(q,extra(w,n)) if extra is not None else q
    scores=[score(w) for w in words]
    hard={i for i,q in enumerate(scores) if q>fee+n*log(2)/3}
    if not hard or not weak:
        return tuple(sorted(hard)) or None
    keep=hard|{i for i,v in enumerate(scores) if v>fee}
    for i,u in enumerate(words):
        if i in keep:
            continue
        total=u.bit_count()
        for j in hard:
            k=words[j].bit_count()
            count=(u&words[j]).bit_count()
            if split((count,total-count),(k,n-k))>log(len(hard)*len(words)):
                keep.add(i)
                break
    return tuple(sorted(keep))


class PatternBook(ReturnBook):
    form=True
    match=True
    weak=True
    flat=False

    def __init__(self,d,n):
        super().__init__(d,n)
        self.samples=deque(maxlen=64)
        self.subset=None
        self.t=0
        if self.match:
            self.targets=tuple(_Claim(2) for _ in range(d))
            self.prior=[.4,.2]+[.2/d]*(2*d)
            self.weights=self.prior

    def identity(self,word):
        if self.flat:
            return ()
        if self.form:
            if self.t and not self.t%8:
                self.subset=projection(self.samples,self.weak)
            self.samples.append(word)
            self.t+=1
        if self.subset is None:
            return word
        return tuple((i,word[i]) for i in self.subset)

    def views(self,site,word):
        rows=super().views(site,word)
        if self.match:
            return (*rows,*(Relation(q,x) for q,x in zip(self.targets,word,strict=True)))
        return rows


class Formed(Together):
    book_type=PatternBook


class Lean(ShortBook):
    book_type=PatternBook


class MatchedBook(PatternBook):
    form=False


class Matched(Together):
    book_type=MatchedBook


class AddressBook(PatternBook):
    match=False


class Address(Together):
    book_type=AddressBook


class HardBook(PatternBook):
    weak=False


class Hard(Together):
    book_type=HardBook


class EmptyBook(PatternBook):
    flat=True


class FlatKey(Together):
    book_type=EmptyBook
