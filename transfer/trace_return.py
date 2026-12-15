"""Recreate a reported Recall life and ask whether a signed price changed a choice.

Uses only public files. No private tapes, supplied solution or network.
Run on the recorded interpreter/dependencies for exact float checks.
See the transfer guide. This is not a novel test or the default Agent.
"""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json

from transfer.frozen import reference,restore
from transfer.recall import Recall,fork,SPAN
from transfer.reserve import Reserve
from transfer.witness import RESULTS,index,canonical


def confirm(case):
    raw=(RESULTS/"recall.json").read_bytes()
    fees=json.loads((RESULTS/"recall-cost.json").read_bytes())
    if not fees or any(r["summary_sha256"]!=sha256(raw).hexdigest() for r in fees):
        raise ValueError("Receipt and summary disagree")
    report=json.loads(raw)
    hashes=index(report,json.loads((RESULTS/"recall-digests.json").read_bytes()))
    w=Recall(report["plan"]["namespace"],*case[:4])
    row=w.external("reserve",{"reserve":Reserve})
    exact=sha256(canonical([[report["key"],*case],row])).hexdigest()
    if exact!=hashes[case]:
        raise ValueError("The original choices, bills, probes or scores did not match")
    return w,row,exact


def changed(w,root,kind,recorded):
    side=int(kind=="memory")
    address,sign=reference(w.home,side)  # Evaluator only, not an input.
    old=root.actor.saved[address].last
    tape,_=fork(w.home,kind,actor=deepcopy(root))
    if tape!=recorded:
        raise ValueError("Changed history before the intervention")
    experiment=deepcopy(root)
    agent=experiment.actor
    agent.locked=True
    agent.trace=[]
    _,data=fork(w.home,kind,actor=experiment)
    out=[]
    for j,((a,b,c,regular,active),(_,g,h,ok)) in enumerate(zip(agent.trace[:SPAN],data,strict=True)):
        if g==h or h!=side or address not in active or len(active)!=1 or a==b:
            continue
        price=active[address].price
        if price*sign>=0 or old.price*sign<=0:
            continue
        out.append(dict(step=j+1,lag=address[0],column=address[1],gate=address[2],
                        polarity=address[3],actual=a,old_sign=b,remove=c,ordinary=regular,
                        stored=round(old.price,6),current=round(price,6),correct=bool(ok)))
    return dict(fixes=sum(r["correct"] for r in out),harms=sum(not r["correct"] for r in out),
                first=out[0] if out else None)


def attest(area="short",index=0,spread="narrow",law="carry"):
    case=area,index,spread,law,"reserve"
    w,row,exact=confirm(case)
    root=restore(w,row["tapes"])
    crossed={k:changed(w,root,k,row["tapes"]["home"][3][k]) for k in ("visible","memory")}
    pay={k:round(row["score"][k+"_pay"],3) for k in ("same","visible","memory","both")}
    return dict(case=case,sha256=exact,paid=row["score"]["turns"],prefix=root.steps,
                prices_per_100=pay,frozen_inventory=crossed)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--area",choices=("short","long"),default="short")
    cli.add_argument("--index",type=int,choices=range(4),default=0)
    cli.add_argument("--spread",choices=("narrow","wide"),default="narrow")
    cli.add_argument("--law",choices=("carry","trick"),default="carry")
    print(json.dumps(attest(**vars(cli.parse_args())),sort_keys=True))
