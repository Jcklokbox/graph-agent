"""Read the independent cold reservation rules and apply them as written."""
from argparse import ArgumentParser
from pathlib import Path
from random import Random
from statistics import fmean

from transfer.panel import panel


def summarize(p,rows,m):
    def data(a):
        return [rows[a,i,"reservation","standard",m]["score"] for i in p["calendars"]]
    skill=cold=first=True
    totals=[0,0]
    for a in p["areas"]:
        z=data(a)
        def avg(k):
            return fmean(r[k] for r in z)
        tail=[avg(k) for k in ("direct_tail_aligned_correct","direct_tail_conflict_correct","reserve_tail_collected")]
        early=[avg(k) for k in ("cold_aligned_collected","cold_conflict_collected","cold_gain")]
        wins=[]
        for c in (0,1):
            block=[r for r in z if r["first_conflict"]==c]
            if len(block)!=8 or sum(r["first_target"] for r in block)!=4:
                raise ValueError("Wrong first encounter strata")
            wins.append(sum(r["first_collected"] for r in block))
            totals[c]+=wins[-1]
        skill &= min(tail)>=.70
        first &= min(wins)>=5
        cold &= min(early[:2])>=.70 and early[2]>=.15
        print(m,a,"tail",*[round(x,4) for x in tail],"first",*wins,
              "cold",*[round(x,4) for x in early],
              "late/joint gain/all",*[round(avg(k),4) for k in ("late_collected","joint_gain","mean_payment")])
    first &= min(totals)>=12
    print("Combined",m,"first",totals,"preparation, transfer, cold:",skill,first,cold)
    return skill,first,cold


def compare(p,rows,m,ref):
    def gain(a,i,name):
        return rows[a,i,"reservation","standard",name]["score"]["cold_gain"]
    difference=[[gain(a,i,m)-gain(a,i,ref) for i in p["calendars"]] for a in p["areas"]]
    rng=Random(142026)
    sample=sorted(fmean(fmean(rng.choice(row) for _ in row) for row in difference) for _ in range(10000))
    point=list(map(fmean,difference))
    return point,fmean(point),sample[249],sample[9749]


def report(path,primary="weave",reference="notebook"):
    p,rows=panel(path)
    if p["areas"]!=["brook","march"] or p["calendars"]!=list(range(16)):
        raise ValueError("Require the full calendar set")
    criteria={m:summarize(p,rows,m) for m in p["methods"]}
    regions,delta,lo,hi=compare(p,rows,primary,reference)
    advantage=(all(criteria[primary]) and criteria[reference][0] and
               min(regions)>0 and delta>=.03 and lo>0)
    print(primary,"vs",reference,"paired early gain",regions,delta,(lo,hi),
          "advantage under the registered rule:",advantage)


def purchases(path):
    """Buy, obtain access, collect. At the first conflict, separate
    choosing the earlier signal from choosing the local display."""
    from collections import Counter
    from transfer.challenge import Challenge, WAIT
    p,rows=panel(path)
    for m in p["methods"]:
        pattern,offer,window=Counter(),Counter(),Counter()
        for (area,i,t,l,n),row in rows.items():
            if m!=n:
                continue
            w=Challenge(p["namespace"],area,i,t,l)
            if w.external(n,{},saved=row["tapes"])["score"]!=row["score"]:
                raise ValueError("Different payoff")
            actions=row["tapes"]["actions"]
            start=cold=0
            for j,z in enumerate(w._trials):
                fork=start+1+len(z.transit)
                a,b=actions[fork:fork+2]
                start=fork+2
                if not z.deferred or j<w._cutoff-64:
                    continue
                phase="tail" if j<w._cutoff else "cold"
                if phase=="cold":
                    cold+=1
                    if cold>16:
                        break
                result="wait" if a==WAIT else "bad" if a!=z.target else "open" if b!=a else "claim"
                level="same" if z.target==z.echo else "conflict"
                window[phase,level,result]+=1
                if j==w._cutoff:
                    pattern[level,result]+=1
                    if level=="conflict":
                        offer["wait" if a==WAIT else "cue" if a==z.target else "display"]+=1
        print(m,"first conflict",dict(offer),"breakdown: wait/wrong/valid-not-collected/collected")
        for title,level in (("tail","same"),("cold","same"),("cold","conflict")):
            print(" ",title,level,*[window[title,level,k] for k in ("wait","bad","open","claim")])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    cli.add_argument("--primary",default="weave")
    cli.add_argument("--reference",default="notebook")
    args=cli.parse_args()
    report(**vars(args))
    purchases(args.path)
