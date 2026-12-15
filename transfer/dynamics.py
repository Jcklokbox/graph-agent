"""Shared physical estimator. Only binary measurements and chosen actions.

Packed histories score small literal tables, one per predicted input.
A prediction is defined only when every compatible completion agrees.
A newly observed mismatch may expose one additional condition. This
is a restricted deterministic model with explicit abstention, not a
representation of general uncertainty about future transitions.
"""
from functools import lru_cache
from itertools import combinations
from math import ceil,comb,log2


def packed(rows):
    return tuple(sum((x==1)<<j for j,x in enumerate(bits)) for bits in zip(*rows,strict=True))


@lru_cache(maxsize=4096)
def bits_of_evidence(n,miss):
    # Against a fair coin. Not a certificate under biased selection.
    tail=sum(comb(n,r) for r in range(miss+1))
    return n-log2(tail)


def reading(x):
    return sum(1<<(2*i+(s>0)) for i,s in enumerate(x) if s is not None)


def predict(rules,observed):
    v=None
    for mask,sign in rules:
        if mask&observed==mask:
            if v is not None and v!=sign:
                return None
            v=sign
    return v


def tables(frames,degree):
    """One best subset per output, by strongly supported coverage.

    Enumerate the same literal groups and use the same per-row screen.
    Keep every identified row of ONE table. Prefer smaller addresses
    on equal evidence, then first in input order (not invariant).
    """
    n=len(frames)
    source=packed((*x,a) for x,a,_ in frames)
    target=packed(y for x,a,y in frames)
    d=len(source)
    depth=min(d,degree)
    fee=ceil(log2(64*2*sum(comb(d,k)*2**k for k in range(1,depth+1))*len(target)))
    whole=(1<<n)-1
    columns=tuple((whole^x,x) for x in source)
    support=[0.]*len(target)
    best=[() for t in target]
    for k in range(1,depth+1):
        for subset in combinations(range(d),k):
            rows=[(whole,0)]
            for i in subset:
                rows=[(a&b,p|(1<<(2*i+v))) for a,p in rows for v,b in enumerate(columns[i])
                      if (a&b).bit_count()>=fee]
            scores={}
            table={}
            for group,address in rows:
                m=group.bit_count()
                for j,out in enumerate(target):
                    hits=(out&group).bit_count()
                    miss=min(hits,m-hits)
                    if (miss+1)*8>m+2:
                        continue
                    bits=bits_of_evidence(m,miss)
                    if bits<fee:
                        continue
                    scores[j]=scores.get(j,0.)+bits
                    table.setdefault(j,[]).append((address,1 if hits*2>m else -1))
            for j,value in scores.items():
                if value>support[j]:
                    support[j]=value
                    best[j]=tuple(table[j])
    return tuple(best)


def qualifier(records,base,j,minimum=1):
    """Exactly one extra literal marked every error and no success."""
    ok=wrong=seen=0
    shared=-1
    for x,a,y in records:
        mask=reading((*x,a))
        v=predict(base,mask)
        if v is None:
            continue
        if v==y[j]:
            ok+=1
            seen|=mask
        else:
            wrong+=1
            shared&=mask
    term=shared&~seen
    if wrong and ok>=16 and term.bit_count()==1:
        return term,wrong>=minimum
    return None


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
