"""Small public slices of open results; no tapes or individual payments.

Write from verified private open tapes, read with only the public
summary. We average tasks *before* calculating the across-calendar
standard error, never treating two tasks as two independent samples.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite,sqrt
from pathlib import Path
from statistics import fmean,variance


def contrast(left,right):
    if not left or len(left)!=len(right):
        raise ValueError("Missing or unpaired regions")
    rows=[[x-y for x,y in zip(u,v,strict=True)] for u,v in zip(left,right,strict=True)]
    if any(len(r)<2 for r in rows):
        raise ValueError("Need two or more calendars per region")
    mean=fmean(map(fmean,rows))
    se=sqrt(sum(variance(r)/len(r) for r in rows))/len(rows)
    return mean,mean-2*se,mean+2*se


def extract(source,summary,fields):
    from transfer.panel import panel
    plan,cases=panel(source)
    if (source/"summary.json").read_bytes()!=summary:
        raise ValueError("Unmatched public record")
    if not fields or len(set(fields))!=len(fields) or set(fields)-set(plan["fields"]):
        raise ValueError("Choose distinct protocol fields")
    def values(law,m,k):
        return [[fmean(cases[a,i,t,law,m]["score"][k] for t in plan["tasks"])
                 for i in plan["calendars"]] for a in plan["areas"]]
    return dict(summary_sha256=sha256(summary).hexdigest(),values={
        k:{l:{m:values(l,m,k) for m in plan["methods"]} for l in plan["laws"]} for k in fields})


def validate(record,summary):
    if record["summary_sha256"]!=sha256(summary).hexdigest() or not record["values"]:
        raise ValueError("Wrong summary or empty record")
    report=json.loads(summary)
    p=report["plan"]
    def same(x,y):
        return abs(x-y)<1e-7
    for field,laws in record["values"].items():
        if set(laws)!=set(p["laws"]) or field not in p["fields"]:
            raise ValueError("Wrong laws or field")
        for l,rows in laws.items():
            if set(rows)!=set(p["methods"]):
                raise ValueError("Missing method")
            for m,v in rows.items():
                if (len(v)!=len(p["areas"]) or any(len(r)!=len(p["calendars"]) or
                        any(type(x) not in (float,int) or not isfinite(x) for x in r) for r in v)):
                    raise ValueError("Wrong dimensions or price")
                if not same(fmean(map(fmean,v)),report["scores"][l][m][field]):
                    raise ValueError("Wrong mean")
                first=p["methods"][0]
                if m!=first:
                    stored=report["against_first"][l][m][field]
                    if not all(same(x,y) for x,y in zip(contrast(v,rows[first]),stored,strict=True)):
                        raise ValueError("Wrong interval")


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("summary",type=Path,help="public results/NAME.json")
    cli.add_argument("--from-open",type=Path,help="private directory with same summary and tapes")
    cli.add_argument("--fields",nargs="+")
    cli.add_argument("--compare",nargs=2,metavar=("TEST","RIVAL"))
    args=cli.parse_args()
    base=args.summary
    path=base.with_name(base.stem+"-matched.json")
    public=base.read_bytes()
    if args.from_open:
        from transfer.study import canonical,install
        row=extract(args.from_open,public,args.fields)
        validate(row,public)
        install(path,canonical(row))
    record=json.loads(path.read_bytes())
    validate(record,public)
    if args.compare:
        a,b=args.compare
        for k,laws in record["values"].items():
            for l,methods in laws.items():
                print(k,l,a,"-",b,*(round(x,4) for x in contrast(methods[a],methods[b])))
    print("Matched public means and intervals:",path.name)


if __name__=="__main__":
    main()
