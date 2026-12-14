"""Account for Field income and the return-memory trade on paid tapes.

No agent is run. Inspect stored actions and recompute the charged
probabilities. Keep neutral transition steps in the overall comparison;
exclude them only for the separate resource-decision diagnostic.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import fmean

from field_panel import worlds
from field_panel.report import inspect
from transfer.panel import panel
from transfer.study import estimate


def gather(path,methods,law):
    plan,rows=panel(path)
    if plan["tasks"]!=["field"] or not set(methods)<=set(plan["methods"]) or law not in plan["laws"]:
        raise ValueError("Need an exposed Field comparison with these actors and law")
    result={}
    for (a,i,t,l,m),row in rows.items():
        if m not in methods or l!=law:
            continue
        name=plan["namespace"]
        if plan["domain"]=="repeat":
            name+=f":{a}"
        data=inspect(row["tapes"],name,i,m)
        score={f"{task}/{branch}":100*x["expected"]/worlds.HORIZON for (task,branch),x in data.items()}
        if abs(fmean(score.values())-row["score"]["expected"])>1.e-9:
            raise ValueError("Wrong total")
        for branch in ("live","null"):
            tape=worlds.Tape(name,i,"resource")
            world=tape.stream(branch)
            ob=next(world)
            paid=[]
            for tick,c in enumerate(data["resource",branch]["actions"]):
                if ob.preferred is not None:
                    paid.append(100*ob.rates[int(c)])
                if tick+1<worlds.HORIZON:
                    ob=world.send(int(c))
            if len(paid)!=96 or tape.cut!=64:
                raise ValueError("Unknown resource calendar")
            score[f"decision/{branch}/before"]=fmean(paid[:64])
            score[f"decision/{branch}/late"]=fmean(paid[64:])
        result[a,i,t,m]=score
    return plan,result


def report(path,methods,law):
    plan,rows=gather(path,methods,law)
    a,b=methods
    for k in next(iter(rows.values())):
        v={(z,i,t):x[k] for (z,i,t,m),x in rows.items() if m==a}
        w={key:rows[(*key,b)][k] for key in v}
        gap=estimate({key:x-w[key] for key,x in v.items()},plan)
        print(k,*[round(x,4) for x in (fmean(v.values()),fmean(w.values()),*gap)])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--compare",nargs=2,default=("together","context"))
    p.add_argument("--law",default="open")
    args=p.parse_args()
    report(args.path,args.compare,args.law)
