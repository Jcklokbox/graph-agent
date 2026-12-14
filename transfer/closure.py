"""Price a partly predicted word when every possible completion agrees.

The input tables have one address per next-bit prediction and contain
at most one row per assignment to that address. A missing row is NOT
a vote. The default requires all compatible assignments, not a sample.
"""
from functools import lru_cache

from transfer.menu import Cautious


@lru_cache(maxsize=4096)
def scope(first):
    # A literal and its negation are adjacent bits in the address.
    result=first
    while first:
        b=first&-first
        first^=b
        result|=1<<((b.bit_length()-1)^1)
    return result


def resolve(table,word,strict=True):
    if not table:
        return None
    initial=table[0][0]
    full=scope(initial)
    known=word&full
    missing=initial.bit_count()-known.bit_count()
    n=0
    sign=None
    for address,outcome in table:
        if address&known==known:
            if sign is not None and sign!=outcome:
                return None
            n+=1
            sign=outcome
    if strict and n!=1<<missing:
        return None
    return sign


class AllRows(Cautious):
    """Use no value for an unknown input unless it cannot affect the answer."""
    strict=True

    def answer(self,j,word):
        if j not in self.notes:
            return resolve(self.edges[j],word,self.strict)
        tab,(term,ready)=self.notes[j]
        v=resolve(tab,word,self.strict)
        if v is None:
            return None
        if term&word:
            return -v if ready else None
        return v if scope(term)&word else None


class SomeRows(AllRows):
    """Weaker control: ignore unobserved entries if known ones agree."""
    strict=False
