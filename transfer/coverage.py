"""Inspect already paid observations in the final complete refit.

Do not learn a new policy or change a paid decision. Count which
local transition evidence is missing at joint purchases, and when
extra conditioning limits a forecast at the next step.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time

from transfer.bargain import Bargain
from transfer.spark import Spark
from transfer.junction import FRESH
from transfer.closure import resolve
from transfer.fragments import predict,reading
from transfer.subset import tables
from transfer.panel import panel

NAMES="STGHPMDXYRQJA"


def address(w):
    return "".join(NAMES[i] for i in w.order)+"A"


def names(tab,w):
    occupied={m for m,_ in tab}
    bits=next(iter(occupied),0)
    return "".join(sorted(x for j,x in enumerate(address(w)) if bits&(3<<(2*j))))


def window(w,actions,stop,n=1024):
    state=w.start
    rows=[]
    for i in range(stop):
        a=2*int(actions[i])-1
        z=w.advance(i,a,state)
        if i>=stop-n:
            def unpack(i,state):
                u=w.sensor(i,state,0)
                return tuple(2*x-1 for x in (*u[:w.v],*u[w.v+1:]))
            rows.append((unpack(i,state),a,unpack(i+1,z)))
        state=z
    return rows,state


def inspect(w,tapes,stamp,fit=tables):
    data,state=window(w,tapes[0],stamp)
    cols=fit(data,4)
    labels=address(w)
    chosen={k:cols[labels.index(k)] for k in "MGRJH"}
    sizes={k:(names(seq,w),len(seq)) for k,seq in chosen.items()}
    support=Counter((x[labels.index("P")],a) for x,a,y in data
                    if x[labels.index("X")]==1-2*w.offset[7])
    observed=[]
    for i in range(stamp,min(stamp+128,w.count)):
        a=2*int(tapes[0][i])-1
        if i in w.events:
            view=w.sensor(i,state,0)
            bits=tuple(2*v-1 for v in (*view[:w.v],*view[w.v+1:]))
            def step(x,cmd):
                word=reading((*x,cmd))
                return tuple(predict(q,word) for q in cols)
            skipped=set()
            for cmd in (-1,1):
                scores=step(bits,cmd)
                after=step(scores,None)
                for label in "MRJ":
                    if scores[labels.index(label)] is None:
                        skipped.add(label)
                for label in "GH":
                    if after[labels.index(label)] is None:
                        skipped.add(label)
            observed.append((w.queue[i],"".join(sorted(skipped))))
        state=w.advance(i,a,state)
    return sizes,observed,support


def report(path):
    p,rows=panel(path)
    hits=Counter()
    missed=Counter()
    supports=Counter()
    for key,r in rows.items():
        a,i,t,l,m=key
        if m!="menu" or l!="carry":
            continue
        w=Bargain(p["namespace"],a,i,t,l)
        end=((w.count-128-15)//128)*128+15
        sizes,forks,support=inspect(w,r["tapes"],end)
        for label,v in sizes.items():
            hits[(label,*v)]+=1
        missed.update(forks)
        supports[min(support.values())]+=1
    return hits,missed,supports


def compare(w,acts,at):
    stamp=15+128*((at-15)//128)
    data,state=window(w,acts,stamp)
    for j in range(stamp,at):
        state=w.advance(j,2*int(acts[j])-1,state)
    cols=tables(data,4)
    labels=address(w)
    route=cols[labels.index("G")]
    tag=names(route,w)
    def pick(x,a,fn):
        mask=reading((*x,a))
        p=tuple(predict(t,mask) for t in cols)
        return fn(route,reading((*p,None)))
    rows=Counter()
    for signs in FRESH:
        bits=w.sensor(at,state,0,signs,(1,1))
        x=tuple(2*v-1 for v in (*bits[:w.v],*bits[w.v+1:]))
        for a in (-1,1):
            g=(1-2*w.offset[2])*w.orientation*signs[2]*a
            z=[pick(x,a,f) for f in (predict,resolve,lambda t,y:resolve(t,y,False))]
            rows.update([tuple(0 if v is None else g*v for v in z)])
    return tag,len(route),rows
def diagnose(root):
    p,records=panel(root)
    stat=Counter()
    counts=Counter()
    for (a,i,t,l,m),r in records.items():
        if m!="menu" or l!="carry":
            continue
        w=Spark(p["namespace"],a,i,t,l)
        for k,stop in (("first",w.cut),("late",w.count-128)):
            d,n,qs=compare(w,r["tapes"][0],stop)
            stat[t.split("_")[0],k,d,n]+=1
            for q,num in qs.items(): counts[t.split("_")[0],k,q]+=num
    return stat,counts

if __name__=="__main__":
    begin=process_time()
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--spark",action="store_true",help="physical sign, not the realized malfunction")
    args=parser.parse_args()
    for row in (diagnose if args.spark else report)(args.directory):
        print(row)
    print("CPU",process_time()-begin)
