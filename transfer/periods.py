"""Reconstruct which period won an active offer on the same paid history."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time

from transfer.panel import panel
from transfer.seasons import Seasons
from transfer.weather import WeatherArm, WeatherEdge


def audit(root):
    start=process_time()
    p,rows=panel(root)
    counts=Counter()
    total=0
    for (area,i,t,l,m),r in rows.items():
        if m not in ("weatheredge","weatherarm") or l!="new":
            continue
        w=Seasons(p["namespace"],area,i,t,l)
        ticks=set(w.sites[w.cut:])
        calls=[]
        class Observe({"weatheredge":WeatherEdge,"weatherarm":WeatherArm}[m]):
            def step(self,x):
                a=super().step(x)
                site,_=self.pending
                if len(calls) in ticks:
                    if self.uses_clock:
                        j=max(range(len(site.leads)),key=site.leads.__getitem__)
                        k=site.periods[j]
                    else:
                        k=0
                    counts[m,t,k,self.changed]+=1
                calls.append(a)
                return a
        if w.external(m,{m:Observe})!=r:
            raise ValueError("Different policy")
        total+=len(calls)
    for m in ("weatherarm","weatheredge"):
        for t in p["tasks"]:
            by_period=[sum(counts[m,t,k,b] for b in (True,False)) for k in range(7)]
            changed=[counts[m,t,k,True] for k in range(7)]
            print(m,t,sum(by_period),by_period,sum(changed),changed)
    print(total,"paid commands repeated",round(process_time()-start,3),"additional CPU seconds")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    audit(**vars(cli.parse_args()))
