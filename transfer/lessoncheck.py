"""Paired first-command transfer and exact re-use across P13–P16.

Run on the parent of the four extracted evidence directories.
This is a readout of saved tapes, not a new behavioral trial.
"""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import fmean

from transfer.flip import Flip
from transfer.panel import overlap, panel
from transfer.ties import first


def report(root):
    gate = panel(root/"gate")
    dissent = panel(root/"dissent")
    prior = panel(root/"flip")
    anchor = panel(root/"anchor")
    print("Cases, commands replicated across versions:")
    print("dissent vs gate",overlap(dissent,gate))
    print("anchor vs flip",overlap(anchor,prior))
    p,r = anchor
    issue = set()
    for a,i in product(p["areas"],p["calendars"]):
        w = Flip(p["namespace"],a,i,"straight","FF")
        result = first(w,r[a,i,"straight","FF","rewrite"])
        if len(result)>1 and result[3]:
            issue.add((a,i,"FF"))

    def both(table,method):
        return {(a,i,l) for a,i,l in product(p["areas"],p["calendars"],("LL","FF"))
                if all(table[a,i,t,l,method]["score"]["first"] for t in p["tasks"])}
    old = both(r,"rewrite")
    print("Shared-law success on both maps:")
    for study,table in (prior,anchor):
        for method in study["methods"]:
            now = both(table,method)
            count = changed = commands = 0
            for (a,i,t,l,k),row in table.items():
                if k!=method:
                    continue
                other = table[a,i,t,l,"rewrite"]
                count += 1
                changed += row["tapes"]!=other["tapes"]
                commands += sum(u!=v for u,v in zip(row["tapes"][0],other["tapes"][0],strict=True))
            print(method,"both",len(now),"recovered",len(issue&now),"of",len(issue),
                  "lost",len(old-now),"new",len(now-old),
                  "changed lives vs Rewrite",changed,"of",count,"commands",commands)

    fields = ("first","other_early","other_late","teacher_late","common","earned")
    print("Study, map, shared, method",*fields)
    for name,(plan,rows) in zip(("gate","dissent","flip","anchor"),(gate,dissent,prior,anchor),strict=True):
        for maps in ([plan["tasks"]] if name in ("gate","dissent") else [[t] for t in plan["tasks"]]):
            for shared,m in product((True,False),plan["methods"]):
                z = [r["score"] for (a,i,t,law,k),r in rows.items()
                     if m==k and t in maps and (law[0]==law[1])==shared]
                print(name,"+".join(maps),shared,m,*(round(fmean(r[h] for r in z),2) for h in fields))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    report(**vars(cli.parse_args()))
