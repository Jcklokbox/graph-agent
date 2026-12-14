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


def extract(source,summary,fields,split=False):
    from transfer.panel import panel
    plan,cases=panel(source)
    if (source/"summary.json").read_bytes()!=summary:
        raise ValueError("Unmatched public record")
    if not fields or len(set(fields))!=len(fields) or set(fields)-set(plan["fields"]):
        raise ValueError("Choose distinct protocol fields")
    def slices(tasks):
        def values(law,m,k):
            return [[fmean(cases[a,i,t,law,m]["score"][k] for t in tasks)
                     for i in plan["calendars"]] for a in plan["areas"]]
        return {k:{l:{m:values(l,m,k) for m in plan["methods"]}
                   for l in plan["laws"]} for k in fields}
    result=dict(summary_sha256=sha256(summary).hexdigest(),values=slices(plan["tasks"]))
    if split:
        result["tasks"]={t:slices([t]) for t in plan["tasks"]}
    return result


def dimensions(p,v):
    if (len(v)!=len(p["areas"]) or any(len(r)!=len(p["calendars"]) or
            any(type(x) not in (float,int) or not isfinite(x) for x in r) for r in v)):
        raise ValueError("Wrong dimensions or price")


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
                dimensions(p,v)
                if "tasks" in record:
                    parts=record["tasks"]
                    if set(parts)!=set(p["tasks"]):
                        raise ValueError("Missing paired condition")
                    for sub in parts.values():
                        dimensions(p,sub[field][l][m])
                    for a,region in enumerate(v):
                        for i,x in enumerate(region):
                            if not same(fmean(sub[field][l][m][a][i] for sub in parts.values()),x):
                                raise ValueError("Wrong condition breakdown")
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
    cli.add_argument("--split",action="store_true",help="also save the named conditions")
    cli.add_argument("--task",help="compare one retained condition, not the pooled report")
    args=cli.parse_args()
    base=args.summary
    path=base.with_name(base.stem+"-matched.json")
    public=base.read_bytes()
    if args.from_open:
        from transfer.study import canonical,install
        row=extract(args.from_open,public,args.fields,args.split)
        validate(row,public)
        install(path,canonical(row))
    record=json.loads(path.read_bytes())
    validate(record,public)
    if args.compare:
        a,b=args.compare
        parts=record["tasks"][args.task] if args.task else record["values"]
        for k,laws in parts.items():
            for l,methods in laws.items():
                print(k,l,a,"-",b,*(round(x,4) for x in contrast(methods[a],methods[b])))
    print("Matched public means and intervals:",path.name)


if __name__=="__main__":
    main()
