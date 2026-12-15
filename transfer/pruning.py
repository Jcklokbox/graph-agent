"""Is a long map vetoing a price that a short map can still use?

Cross the command-aware screen and a local physical update. The
outer reader never feeds its labels into a learned policy or a probe.
"""
from copy import deepcopy
from itertools import product
import gzip
import json

from transfer.forkprice import Fork
from transfer.invite import fraction
from transfer.nearmap import NearMap,forecasts
from transfer.renovate import PLAN as BEFORE
from transfer.visible import Reach,ReachSearch,preview


class AllSearch(ReachSearch):
    # Count the same screened addresses in the search fee, then use
    # all current arguments if there is support to search at all.
    budget_only=True


class AllReach(Reach):
    bank=AllSearch


class AllNear(NearMap):
    bank=AllSearch


STAGES={"pre":(288,384),"early":(384,448),"late":(448,544)}
MEASURE=("allowed","selected","correct_map")
FIELDS=tuple(s+"_"+k for s in STAGES for k in MEASURE)
PLAN=dict(BEFORE,namespace="opportunity:open:pruning-1",calendars=tuple(range(4)),read_maps=True)


def observe(w,name,factory):
    windows={n:key for key,(a,b) in STAGES.items() for n in w.tickets[a:b] if w.stream[n][3]!=w.extra[n]}
    report={s:{k:[] for k in MEASURE} for s in STAGES}
    dst=w.order.index(11)

    class Reader:
        def __init__(self,*args):
            self.live=factory(*args)
            self.allowed=False

        def __deepcopy__(self,memo):
            return deepcopy(self.live,memo)

        def learn(self,x):
            p=self.live
            if (p.steps+1)%p.refresh==0:
                # Price selection precedes the physical refresh.
                self.allowed=dst in preview(p.map,action=True)
            p.learn(x)

        def step(self,x):
            p=self.live
            n=p.steps
            a=p.step(x)
            if n in windows:
                bits=p.pending[0]
                sides=tuple(p.map.advance(bits,u) for u in (1,-1))
                if isinstance(p,NearMap) and p.short is not None:
                    sides=forecasts(p.short,bits,*sides)
                expected=tuple(w.signs[dst]*w.motion(n,w.cues[n],u) for u in (1,-1))
                data=report[windows[n]]
                data["allowed"].append(self.allowed)
                data["selected"].append(any(isinstance(q,Fork) and q.test==dst for q in p.links))
                data["correct_map"].append(tuple(v[dst] for v in sides)==expected)
            return a

    result=w.external(name,{name:Reader})
    means={}
    for s,bins in report.items():
        if any(len(v)!=list(windows.values()).count(s) for v in bins.values()):
            raise ValueError("Incomplete observation")
        means.update({s+"_"+k:fraction(v) for k,v in bins.items()})
    result["extra"]=means
    return result


def table(root,plan,key):
    """Expose per-calendar diagnostics, not input or command streams."""
    rows=[]
    for case in product(*(plan[k] for k in ("areas","calendars","tasks","laws","methods"))):
        file=root/("-".join(map(str,case))+".json.gz")
        header,data=json.loads(gzip.decompress(file.read_bytes()))
        if header!=[key,*case] or set(data["extra"])!=set(FIELDS):
            raise ValueError("Unexpected observation")
        rows.append([*case,*(data["extra"][k] for k in FIELDS)])
    return dict(fields=("area","index","task","law","method",*FIELDS),rows=rows)
