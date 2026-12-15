"""Factor the screen on frozen P130 decisions, not on live counterfactual pay.

The physical rule is untouched. Each observed action updates the normal
NearMap history. Readout actions are taken on copies and discarded.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import copy,deepcopy
from hashlib import sha256
from itertools import product
import json

from transfer.exhibit import entry
from transfer.forkprice import Fork
from transfer.joint import describe
from transfer.nearmap import NearMap
from transfer.overlay import consider
from transfer.pruning import PLAN,STAGES,observe
from transfer.reassign import Search,Transfer
from transfer.renovate import Renovate
from transfer.switchboard import source
from transfer.visible import preview
from transfer.witness import canonical


AXES=("old","test","reading","both")


class FixedSearch(Search):
    def fit(self):
        pair=super().fit()
        self.copies=(pair,)*4
        if len(self.rows)>3*(self.horizon-1):
            args=describe(self.rows,self.horizon),pair,self.width,True,preview(self.mapping,action=True)
            self.copies=tuple(consider(*args,free_tests=j in (1,3),free_ids=j in (2,3))
                              for j in range(4))
            if self.copies[-1]!=consider(*args,budget_only=True):
                raise ValueError("Joint relaxation differs")
        return self.copies[0]


def columns(links):
    ids={q.column for q in links}|{q.gate for q in links if q.polarity}
    ids.update(q.alternative for q in links if isinstance(q,Transfer))
    for q in links:
        if isinstance(q,Fork):
            ids.update([q.test,q.low[0],q.high[0]])
    return tuple(sorted(ids))


def read(p,x,links):
    # Only step: neither the price history nor physical fit is written.
    q=copy(p)
    q.history=deepcopy(p.history)
    q.rng=deepcopy(p.rng)
    q.links=links
    q.columns=columns(links)
    q.cache={}
    return NearMap.step(q,x),q.pending


def replay(w):
    windows={j:s for s,(a,b) in STAGES.items() for j in w.tickets[a:b] if w.stream[j][3]!=w.extra[j]}
    observations={s:[] for s in STAGES}

    class Probe(NearMap):
        bank=FixedSearch

        def __deepcopy__(self,memo):
            # P130's separate sensor edits are not actions on the paid
            # path. Do not take a second reading on such a copy.
            q=object.__new__(NearMap)
            memo[id(self)]=q
            q.__dict__=deepcopy(self.__dict__,memo)
            return q

        def step(self,x):
            j=self.steps
            if j not in windows:
                return super().step(x)
            if self.columns!=columns(self.links) or self.links!=self.ledger.copies[0]:
                raise ValueError("Old representation differs")
            copies=[read(self,x,pair) for pair in self.ledger.copies]
            a=super().step(x)
            if copies[0]!=(a,self.pending):
                raise ValueError("Control snapshot changed")
            _,_,p,k,z,t,d=w.stream[j]
            target=int(p*(z if d else t)*source(w.price(j),k,w.extra[j],w.motion(j,w.cues[j],p))>0)
            observations[windows[j]].append((target,*(v for v,_ in copies)))
            return a

    paid=observe(w,"nearmap",Probe)
    out=[]
    for s,rows in observations.items():
        n=len(rows)
        if not n or n!=list(windows.values()).count(s):
            raise ValueError("Incomplete conflicts")
        good=[sum(r[i]==r[0] for r in rows) for i in range(1,5)]
        diff=[sum(r[i]!=r[j] for r in rows) for i,j in ((1,2),(1,3),(2,4),(3,4))]
        field={"pre":"before_clash","early":"first_conflict","late":"conflict"}[s]
        if abs(paid["score"][field]-100*good[0]/n)>1e-8:
            raise ValueError("Conflict payer differs")
        out.append([s,n,*good,*diff])
    return paid,out


def one(case):
    receipt,digest=entry("pruning",case)
    w=Renovate(receipt["plan"]["namespace"],*case[:-1])
    data,rows=replay(w)
    if sha256(canonical([[receipt["key"],*case],data])).hexdigest()!=digest:
        raise ValueError(("Reference changed",case))
    return [[*case[:4],*values] for values in rows]


def main():
    cases=tuple(product(*(PLAN[k] for k in ("areas","calendars","tasks","laws")),("nearmap",)))
    if len(cases)!=96:
        raise ValueError("Incomplete crossing")
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[r for block in pool.map(one,cases) for r in block]
    fields=("area","index","task","condition","window","conflicts",*AXES,
            "test_change","reading_change","reading_given_test","test_given_reading")
    print(json.dumps(dict(cases=len(cases),steps=len(cases)*Renovate.count,
                          fields=fields,rows=rows),allow_nan=False))


if __name__=="__main__":
    main()
