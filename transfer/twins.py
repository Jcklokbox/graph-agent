"""What fraction could take the correct command in BOTH price worlds?

Retrospective, P77 and P79. No new actor, charge, or calendar. Conditional
on the published, matched observations. Frechet bounds, not uncertainty
intervals. Optionally, count actual pairs on the original open tapes.
"""
from argparse import ArgumentParser
from functools import cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import fmean

from transfer.matched import validate


PINS={
    "exchange":"b26b283d499a9aaf57afdd9227f38216de6b2ba9749e98c41d852a02d0f7d42c",
    "spread":"bb60079bf6ae0ecf1596ed347f3381a2967184daf944a64877d7be7d94d527e1",
}
PAIRS={"exchange":(("low","high"),("low","raised"),("high","cut")),
       "spread":(("narrow","wide"),)}


def hits(rate,n):
    k=round(rate*n/100)
    if not 0<=k<=n or abs(100*k/n-rate)>1.e-7:
        raise ValueError("Not a success count")
    return k


def limits(n,p,q):
    # The same events under both laws or prices, two actions,
    # opposite targets within each baseline vs change comparison.
    if n<=0 or any(type(z) is not int or not 0<=z<=n for z in (n,p,q)):
        raise ValueError("Invalid paired counts")
    return max(0,p+q-n),min(p,q)


def panel_counts(parts,task,law,method,a,i):
    def value(k,t=task,l=law):
        return parts[t][k][l][method][a][i]
    if task in ("narrow","wide"):
        n=value("need")
        if int(n)!=n or n<=0 or abs(value("buy")-value("spend" if task=="narrow" else "decline"))>1.e-7:
            raise ValueError("Mismatched opportunities")
        return int(n),hits(value("buy"),int(n))
    # No payer's identities in the public matched cells. When q=1
    # and signs disagree, exactly one of the two wirings makes the
    # sacrifice necessary. Likewise for the two opposite priorities.
    n=sum(value("no_n",l=l) for l in ("carry","trick"))
    if int(n)!=n or n<=0 or n!=sum(value("no_n",t=t) for t in ("low","high")):
        raise ValueError("Mismatched opportunities")
    return int(n),hits(value("premium"),int(n))


@cache
def targets(namespace,domain,area,idx,task,law):
    from transfer.exchange import Exchange
    from transfer.spread import Spread
    spread=domain=="spread"
    model=Spread if spread else Exchange
    world=model(namespace,area,idx,task,law)
    selected={}
    for j in world.events:
        s,_,p=world.stream[j][0]
        t,q=world.targets[j],world.queue[j]
        if s==t:
            continue
        if spread:
            if q or t==world.sign*p:
                continue
        elif j<world.pivot or not q:
            continue
        selected[j]=world.value(j,s,t,p,q)
    return selected


def actual(cases,plan,base,change,law,method,a,i):
    area,idx=plan["areas"][a],plan["calendars"][i]
    def right(task):
        choices=targets(plan["namespace"],plan["domain"],area,idx,task,law)
        moves=cases[area,idx,task,law,method]["tapes"][0]
        return {j:(2*int(moves[j])-1,target) for j,target in choices.items()}
    x,y=right(base),right(change)
    if x.keys()!=y.keys() or any(x[j][1]==y[j][1] for j in x):
        raise ValueError("These decisions are not twins")
    good=lambda d:{j for j,(choice,target) in d.items() if choice==target}
    p,q=good(x),good(y)
    return len(x),len(p),len(q),len(p&q)


def contrast(parts,plan,base,change,law,method,cases=None):
    rows=[]
    for a,i in product(range(len(plan["areas"])),range(len(plan["calendars"]))):
        x,y=(panel_counts(parts,t,law,method,a,i) for t in (base,change))
        n,p=x
        if n!=y[0]:
            raise ValueError("Unequal support")
        q=y[1]
        lo,hi=limits(n,p,q)
        row=[n,p,q,(p+q)/2,lo,hi]
        if cases is not None:
            n2,p2,q2,k=actual(cases,plan,base,change,law,method,a,i)
            if (n2,p2,q2)!=tuple(row[:3]) or not lo<=k<=hi:
                raise ValueError("Actions disagree with public observations")
            row.append(k)
        rows.append(row)
    rates=[fmean(100*r[j]/r[0] for r in rows) for j in range(1,len(rows[0]))]
    return [sum(r[0] for r in rows),*rates]


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("name",choices=tuple(PINS))
    cli.add_argument("--from-open",type=Path)
    args=cli.parse_args()
    root=Path(__file__).with_name("results")
    summary=(root/f"{args.name}.json").read_bytes()
    raw=(root/f"{args.name}-matched.json").read_bytes()
    if sha256(raw).hexdigest()!=PINS[args.name]:
        raise ValueError("Not the original price breakdown")
    record=json.loads(raw)
    validate(record,summary)
    plan=json.loads(summary)["plan"]
    cases=None
    if args.from_open:
        from transfer.panel import panel
        original,cases=panel(args.from_open)
        if original!=plan or (args.from_open/"summary.json").read_bytes()!=summary:
            raise ValueError("Wrong price panel")
    print("Baseline Change Wire Method N Base Changed Mean Both-min Both-max",
          "Both-observed" if cases is not None else "")
    for (base,change),law,method in product(PAIRS[args.name],plan["laws"],plan["methods"]):
        row=contrast(record["tasks"],plan,base,change,law,method,cases)
        print(base,change,law,method,row[0],*(f"{x:.2f}" for x in row[1:]))


if __name__=="__main__":
    main()
