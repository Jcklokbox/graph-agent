"""Replay a complete published Junction life and intervene on its first joint choice.

From a checkout containing the digest vector:
    PYTHONPATH=development python -B -S -m transfer.contact
Add --all to repeat every unique Carry history. All data are exposed
development data, never a qualification. The policy never sees this
grader's names, roles, truth, branches or alternative receipts.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import monotonic,process_time
import json
import os

from transfer.circuit import Circuit
from transfer.junction import Junction,FRESH
from transfer.witness import index
from transfer.study import canonical

STORE=Path(__file__).parent/"results"
EDITS=("untouched","M","R","G","D","invert_M","invert_G","invert_D","no_value")


def registration():
    raw=(STORE/"junction.json").read_bytes()
    records=json.loads((STORE/"junction-cost.json").read_bytes())
    if not records or any(r["summary_sha256"]!=sha256(raw).hexdigest() for r in records):
        raise ValueError("Different charge record")
    report=json.loads(raw)
    return report,index(report,json.loads((STORE/"junction-digests.json").read_bytes()))


def intervene(q,j,flip=False):
    edges=list(q.edges)
    if edges:
        edges[j]=tuple(replace(r,sign=-r.sign) for r in edges[j]) if flip else ()
        q.edges=tuple(edges)


def first(w,learner,state,bill):
    # The hidden labels are used only for intervention, not fitting.
    location=dict(M=5,R=9,G=2,D=6)
    observations={z:[] for z in EDITS}
    greedy={z:[] for z in EDITS}
    score=[]
    support=[]
    for signs in FRESH:
        view=w.sensor(w.cut,state,bill,signs,(1,1))
        bits=tuple(2*b-1 for b in (*view[:w.v],*view[w.v+1:]))
        q=deepcopy(learner)
        q.learn(view)
        before=q.edges,q.destinations
        expected=signs[-1]*w.orientation
        for edit in EDITS:
            q.edges,q.destinations=before
            if edit=="no_value":
                q.destinations=()
            elif edit!="untouched":
                intervene(q,w.order.index(location[edit[-1]]),edit.startswith("invert"))
            price=q.bid(bits)
            greedy[edit].append((price>0)-(price<0))
            b=deepcopy(q)
            action=2*b.step(view)-1
            observations[edit].append(action)
            if edit=="untouched":
                score.append(expected)
                gate=w.order.index(location["G"])
                support.append(q.bids(bits).get(gate,0.)*expected)
        # None of the inspected agents supplies an actual payment or update.
    paid=observations["untouched"]
    def summary(view):
        return dict(right=sum(u==v for u,v in zip(view,score,strict=True)),
                    different=sum(u!=v for u,v in zip(view,paid,strict=True)),
                    ties=view.count(0))
    return dict(actual="".join(str(int(v>0)) for v in paid),
                sampled={z:summary(v) for z,v in observations.items()},
                quotes={z:dict(right=sum(x==y for x,y in zip(v,score,strict=True)),
                               reversed=sum(x==-y for x,y in zip(v,score,strict=True)),
                               ties=v.count(0)) for z,v in greedy.items()},
                positive=sum(x>0 for x in support),
                gate_low=round(min(support),8),gate_high=round(max(support),8))


class Attested(Junction):
    def check(self,actor,state,bill):
        answers=super().check(actor,state,bill)
        start=process_time()
        self.diagnostic=first(self,actor,state,bill)
        self.extra_cpu=process_time()-start
        if self.diagnostic["actual"]!=answers[-len(FRESH):]:
            raise ValueError("Unmodified replay drift")
        return answers


def case(args):
    namespace,key,area,i,task,digest=args
    w=Attested(namespace,area,i,task,"carry")
    before=process_time()
    data=w.external("circuit",{"circuit":Circuit})
    actual=sha256(canonical([[key,area,i,task,"carry","circuit"],data])).hexdigest()
    if actual!=digest:
        raise ValueError("Replayed life differs from the registered full cell")
    return dict(area=area,index=i,task=task,life=actual,cut=w.cut,steps=w.count,
                cpu=process_time()-before,diagnostic_cpu=w.extra_cpu,**w.diagnostic)


def execute(area,i,task,check_all):
    tick=monotonic()
    report,entries=registration()
    p=report["plan"]
    scope=(product(p["areas"],p["calendars"],p["tasks"]) if check_all else [(area,i,task)])
    jobs=[(p["namespace"],report["key"],a,n,t,entries[a,n,t,"carry","circuit"]) for a,n,t in scope]
    if len(jobs)==1:
        row=case(jobs[0])
        print("One matched Carry life from",len(entries),"verified digest entries")
        print("Area",area,"case",i,"orientation",task,"after",row["cut"],"purchases")
        print("Each row concerns 8 joint questions from the same pre-action state.")
        print("Change           answers right      quoted right / reversed / tied")
        for name in EDITS:
            x=row["sampled"][name]
            y=row["quotes"][name]
            print(f"{name:15} {x['right']:8} {y['right']:19} {y['reversed']:10} {y['ties']:7}")
        print("Full life digest:",row["life"])
        print("Illustrative only. Reverse the joint law and right becomes wrong.")
    else:
        with ProcessPoolExecutor(max_workers=5) as pool:
            rows=list(pool.map(case,jobs))
        print(json.dumps(dict(mode="contact",revision=os.environ.get("GA_COMMIT"),
                              elapsed_s=monotonic()-tick,junction=report["evidence"],
                              data=rows),sort_keys=True,allow_nan=False))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--area",choices=("short","long"),default="short")
    cli.add_argument("--index",type=int,choices=range(8),default=0)
    cli.add_argument("--task",choices=("straight","inverted"),default="straight")
    cli.add_argument("--all",action="store_true")
    opts=cli.parse_args()
    execute(opts.area,opts.index,opts.task,opts.all)
