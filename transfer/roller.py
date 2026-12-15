"""Optional vector implementation of the same bounded physical estimator.

No new learner. Batch intersections of matching columns. Every retained
combination earns exactly the same evidence in the same order, including
exact ties, as transfer.subset.tables. No caching of a training example.
"""
from functools import lru_cache
from itertools import combinations
from math import ceil,comb,log2

from transfer.fragments import bits_of_evidence
from transfer.subset import tables


@lru_cache(maxsize=8)
def layout(d,k):
    """One block per subset. Within a block, 00, 01, 10, 11, etc."""
    import numpy as np
    subsets=np.asarray(list(combinations(range(d),k)),dtype=np.int16)
    pattern=np.arange(1<<k)[:,None]>>np.arange(k-1,-1,-1)&1
    ids=(2*subsets[:,None,:]+pattern).reshape(-1,k).astype(np.uint8)
    addresses=(np.uint64(1)<<ids.astype(np.uint64)).sum(axis=1)
    return ids.T.copy(),addresses


def masks(rows):
    import numpy as np
    arr=np.asarray(rows).T
    length=arr.shape[1]
    arr=np.pad(arr==1,((0,0),(0,(-length)%64)))
    return np.packbits(arr,axis=1).copy().view(np.uint64)


def fast(frames,degree):
    import numpy as np
    n=len(frames)
    if not n or n>1024 or not 1<=degree<=4 or not hasattr(np,"bitwise_count"):
        return tables(frames,degree)
    d=len(frames[0][0])+1
    if d>17:
        return tables(frames,degree)
    depth=min(d,degree)
    fee=ceil(log2(64*2*sum(comb(d,k)*2**k for k in range(1,depth+1))*(d-1)))
    old,commands,new=zip(*frames,strict=True)
    source=masks([(*x,a) for x,a in zip(old,commands,strict=True)])
    target=masks(new)
    if source.shape[0]!=d or target.shape[0]!=d-1:
        raise ValueError("Expected same binary sensors in consecutive frames")
    columns=np.empty((2*d,source.shape[1]),dtype=np.uint64)
    columns[1::2]=source
    columns[::2]=source^masks([(1,)]*n)[0]
    support=[0.]*(d-1)
    result=[()]*(d-1)
    for k in range(1,depth+1):
        ids,labels=layout(d,k)
        rows=columns[ids[0]]
        for offset in ids[1:]:
            rows&=columns[offset]
        mass=np.bitwise_count(rows).sum(axis=1,dtype=np.int32)
        keep=np.flatnonzero(mass>=fee)
        if not len(keep):
            continue
        size=mass[keep]
        groups=rows[keep]
        for j,out in enumerate(target):
            # Each disjoint row earns at most its own mass. No larger
            # competing table can beat an exact n; an equal one loses.
            if support[j]==n:
                continue
            hits=np.bitwise_count(groups&out).sum(axis=1,dtype=np.int32)
            miss=np.minimum(hits,size-hits)
            ok=np.flatnonzero((miss+1)*8<=size+2)
            if not len(ok):
                continue
            last=-1
            score=0.
            available=[]
            for i,m,r,h in zip(keep[ok].tolist(),size[ok].tolist(),miss[ok].tolist(),hits[ok].tolist(),strict=True):
                bits=bits_of_evidence(m,r)
                if bits<fee:
                    continue
                key=i>>k
                if key!=last:
                    if score>support[j]:
                        support[j],result[j]=score,tuple(available)
                    last=key
                    available=[]
                    score=0.
                available.append((int(labels[i]),1 if h*2>m else -1))
                score+=bits
            if score>support[j]:
                support[j],result[j]=score,tuple(available)
    return tuple(result)
