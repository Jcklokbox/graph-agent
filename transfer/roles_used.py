"""Reconstruct selected contrasts, not just the income or the active flag."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time
from transfer.panel import panel
from transfer.study import METHODS, WORLDS


def roles(path,method,law):
    then=process_time()
    p,rows=panel(path)
    counts=Counter()
    for (a,i,t,l,m),r in rows.items():
        if m!=method or l!=law:
            continue
        w=WORLDS[p["domain"]](p["namespace"],a,i,t,l)
        actor=METHODS[m](6,w.k,w.v,w.seed)
        x=w.frame(w.inputs[0],.5)
        prior=None
        for j,(actual,bill) in enumerate(zip(r["tapes"][0],bytes.fromhex(r["tapes"][1]),strict=True)):
            bid=actor.step(x)
            if bid!=int(actual):
                raise ValueError("Policy drift")
            if j in w.at:
                if w.at[j]>=len(w.cycles)-64:
                    wanted=w.wants(w.cycles[w.at[j]][2])
                    words=set(actor.selected or ())
                    cues=set(w.words[1:3])
                    active=w.available(prior)
                    optimum=wanted if active else w.c
                    if not words:
                        marker="none"
                    elif words==cues:
                        marker="last"
                    elif w.words[0] in words and len(cues & words)==1:
                        marker="since"
                    else:
                        marker="other"
                    counts[marker,"ready" if active else "spent",bid==optimum]+=1
                prior=bid
            x=w.frame(w.inputs[j+1],bill/(w.coins or 100))
            actor.learn(x)
    for marker in ("none","last","since","other"):
        print(marker,[(k,*[counts[marker,k,b] for b in (False,True)]) for k in ("ready","spent")])
    print(sum(counts.values()),"late target visits,",round(process_time()-then,3),"CPU seconds")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    cli.add_argument("--method",default="weave")
    cli.add_argument("--law",default="joint")
    roles(**vars(cli.parse_args()))
