"""Analyse a change alarm on actual P83 schedules. No actions or new payments."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean,median
from time import process_time,monotonic

from transfer.panel import panel
from transfer.shadow import stream
from transfer.tour import Tour
from transfer.change_code import Alarm


def seen(w,tapes):
    for tag,bits,*_ in stream(w,tapes):
        yield tag,bits
    ctx=w.home
    state=ctx.start
    v=ctx.v
    for j,a in enumerate(tapes["home"][0]):
        x=ctx.sensor(j,state,.5)
        yield "home",(*x[:v],*x[v+1:])
        state=ctx.advance(j,2*int(a)-1,state)


def check(args):
    began=process_time()
    n,c,t=args
    w=Tour(n,*c[:-1])
    alarm=Alarm(12)
    signals=[]
    starts={}
    for j,(key,bits) in enumerate(seen(w,t)):
        starts.setdefault(key,j)
        r=alarm.read(bits)
        if r:
            signals.append((key,j+1-starts[key],r[0]))
    assert j==9343 and len(starts)==11
    noticed={}
    for key,lag,width in signals:
        if key!="out" and lag<=24:
            noticed.setdefault(key,(lag,lag-width))
    long=sum(key=="out" for key,_,_ in signals)
    home=sum(key=="home" and lag>24 for key,lag,_ in signals)
    rest=sum(lag>24 and key not in ("out","home") for key,lag,_ in signals)
    return long,home,rest,noticed,process_time()-began


def audit(path):
    start=monotonic()
    p,rows=panel(path)
    cases=[(p["namespace"],c,r["tapes"]) for c,r in rows.items() if c[-1]=="freight"]
    with ProcessPoolExecutor(6) as pool:
        x=list(pool.map(check,cases))
    print("out, late home, other",*(fmean(r[j] for r in x) for j in range(3)))
    good=[v for r in x for v in r[3].values()]
    print("covered",len(good),10*len(cases),"median delay / start shift",*[median(y) for y in zip(*good)])
    print("frequency",[(k,sum(k in r[3] for r in x)) for k in ("noise","swap","silent","cue","gap","route","stamp","resource","passive","home")])
    print("wall / worker cpu",monotonic()-start,sum(r[4] for r in x))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("tour",type=Path)
    audit(cli.parse_args().tour)
