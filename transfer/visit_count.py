"""Count possible predecessor records on an existing open display.

These are counts before finite cache eviction and rate discounting.
A count match alone does not certify equal membership or useful pricing.
The three old display bits are a diagnostic reference, NOT the correct
address (some of those bits are themselves distractors).
"""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from field_panel.report import inspect
from field_panel.worlds import Tape
from transfer.form import projection
from transfer.panel import panel
from transfer.rekey import conditional
from transfer.screened import Screen


def count(path,method,predictor):
    plan,rows=panel(path)
    if method not in plan["methods"] or plan["domain"]!="screened":
        raise ValueError("Use an existing screened policy")
    totals=defaultdict(list)
    for (a,i,t,l,m),row in rows.items():
        if m!=method:
            continue
        for (task,branch),r in inspect(row["tapes"],plan["namespace"],i,m).items():
            if branch!="live":
                continue
            w=Tape(plan["namespace"],i,task)
            stream=w.stream(branch)
            cur=next(stream)
            screen=Screen(None,f"field:display:one:{plan['namespace']}:{i}:{task}",l)
            raw,words,keys=[],[],[]
            subset=None
            for j,action in enumerate(r["actions"]):
                if j and j%8==0:
                    subset=projection(words[-64:],extra=predictor)
                frame=cur.frame
                screen.time=j
                word=tuple(2*v-1 for v in screen.read((*frame,.5))[:-1])

                def address(reading):
                    if subset is None:
                        return reading
                    return tuple((k,reading[k]) for k in subset)

                key=address(word)
                if cur.preferred is not None and j>=w.cut:
                    last=keys.count(key)
                    retro=sum(address(v)==key for v in words)
                    clean=raw.count(frame)
                    selected=range(12) if subset is None else subset
                    dirt=any(3<=screen.order[k]<3+screen.active for k in selected)
                    totals[l,task].append((clean,last,retro,last==clean,retro==clean,dirt,
                                           retro>clean,retro<clean,last<retro))
                raw.append(frame)
                words.append(word)
                keys.append(key)
                if j+1<len(r["actions"]):
                    cur=stream.send(int(action))
    return totals


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--method",default="formed")
    p.add_argument("--serial",action="store_true")
    args=p.parse_args()
    out=count(args.path,args.method,conditional if args.serial else None)
    print("mode n | mean counts: original logged reindexed | % equal to original (logged, reindexed), "
          "any added noise selected, over, under, logged<reindexed")
    for k,r in sorted(out.items()):
        print(k,len(r)," ".join(f"{fmean(x)*(100 if j>=3 else 1):.1f}" for j,x in enumerate(zip(*r))))
