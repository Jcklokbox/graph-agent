"""Read only previously paid Bargain opportunities, not another policy run.

Use the scorer's conditional regrets (perfect future continuation),
not the realized coins. Positive gap = more lost cents than the rival.
Never select a life on the basis of guesses or successful indicators.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import fmean

from transfer.bargain import Bargain
from transfer.panel import panel
from transfer.study import estimate


def loss(w,i,a):
    s,t,p=w.stream[i][0]
    q=w.queue[i]
    if a==w.wants(s,p,q):
        return 0
    return 8 if q else 29 if p*w.sign==t else 13


def windows(w):
    times=sorted(w.events)
    first=times[0]
    # Price refit (not necessarily physical) when (elapsed-15)%32==0. Local repairs can occur earlier.
    refresh=15+32*((first+1-15+31)//32)
    return dict(first=times[:1],next=times[1:2],next4=times[1:5],next16=times[1:17],
                before=[t for t in times[1:] if t<refresh],
                refit=[t for t in times if t>=refresh][:1],
                tail=times[-128:],life=times)


def all_rows(plan,records,names,judge=Bargain):
    out={}
    if set(names)-{"forecast","conditional","counted","average","revise","retreat","wait","horizon","menu","footnote","cautious","somerows","allrows"}:
        raise ValueError("Use the registered periodic refit schedule")
    for (a,i,t,l,m),data in records.items():
        if m not in names:
            continue
        w=judge(plan["namespace"],a,i,t,l)
        mark=windows(w)
        paid={j:2*int(data["tapes"][0][j])-1 for j in mark["life"]}
        r={j:loss(w,j,v) for j,v in paid.items()}
        if fmean(r.values())!=data["score"]["loss"]:
            raise ValueError("Wrong opportunity accounting")
        out[a,i,t,l,m]=(mark,r,w)
    return out


def report(plan,records,names):
    rows=all_rows(plan,records,names)
    result={}
    for law in plan["laws"]:
        base,other=names
        sessions={(a,i,t):entry for (a,i,t,l,m),entry in rows.items() if l==law and m==base}
        kinds=next(iter(sessions.values()))[0]
        groups={}
        for k in kinds:
            sample={}
            bins={0:[],1:[]}
            own=[]
            rival=[]
            for case,(mark,x,w) in sessions.items():
                mirror,y,v=rows[(*case,law,other)]
                if mark!=mirror or w.stream!=v.stream or w.queue!=v.queue:
                    raise ValueError("Changed exogenous opportunities")
                diff=[x[j]-y[j] for j in mark[k]]
                sample[case]=sum(diff)
                own.extend(x[j] for j in mark[k])
                rival.extend(y[j] for j in mark[k])
                for j,d in zip(mark[k],diff,strict=True):
                    bins[w.queue[j]].append(d)
            groups[k]=dict(extra_per_life=estimate(sample,plan),n=len(own),
                           cost=fmean(own),control=fmean(rival),
                           no_competitor_cents=sum(bins[0]),competitor_cents=sum(bins[1]),
                           n_free=len(bins[0]),n_competing=len(bins[1]))
        result[law]=groups
    return result


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    cli.add_argument("--compare",nargs=2,default=["forecast","conditional"])
    args=cli.parse_args()
    plan,records=panel(args.directory)
    result=report(plan,records,args.compare)
    for law,groups in result.items():
        print(law,"extra cents per life [spread], number, own, rival, pooled gap / counts by future competition")
        for kind,val in groups.items():
            print(kind,*[round(x,3) for x in val["extra_per_life"]],val["n"],
                  round(val["cost"],3),round(val["control"],3),
                  val["no_competitor_cents"],val["n_free"],val["competitor_cents"],val["n_competing"])
