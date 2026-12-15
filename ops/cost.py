"""Compact accounting for one authorized open period.

At closure after reconciliation and checkpoint: print a stripped
index of all clocked charges with --collect. Review it before saving
as transfer/results/<ID>.json. No log, machine metadata, environment,
receipt path or user input is exported. The normal invocation re-reads
that public index and the successful study receipts, without a clock.
The index attests to the author's measurement, not an independent
signature. It cannot detect work outside this clock or a lost suffix.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
import re

from field_panel import watch
from ops.period import MANIFEST,ROOT,check_attempts,ZERO

RESULTS=ROOT/"transfer/results"


def collect(p,folder):
    if folder.name!=p["id"] or not folder.exists():
        raise ValueError("No matching period clock")
    if (folder/"after.json").exists() and watch.read(folder/"after.json")!=ZERO:
        raise ValueError("Switched clock: account for separate fragments manually")
    entries=[]
    if check_attempts(folder,p["settled"],observed=entries)!=p["settled"]:
        raise ValueError("Unsettled charges")
    out=[]
    for _,request,end in entries:
        row=dict(stage=request["stage"],status=end["status"])
        if end["status"]!="interrupted":
            row.update(wall=end["wall_s"],cpu=end["cpu_s"])
            if request["command"][1:4]==["-B","-m","transfer.study"]:
                row["study"]=request["command"][4]
        out.append(row)
    return dict(period=p["id"],settled=p["settled"],charges=out)


def checked(name,root):
    if not re.fullmatch(r"[a-z0-9_-]+",name):
        raise ValueError("Unexpected study")
    summary=(root/(name+".json")).read_bytes()
    costs=json.loads((root/(name+"-cost.json")).read_bytes())
    digest=sha256(summary).hexdigest()
    prices={}
    for row in costs:
        if (row["summary_sha256"]!=digest or row["study"]!=name or row["stage"] in prices
                or not row["stage"].endswith("@"+row["revision"])):
            raise ValueError("Inconsistent published charge for "+name)
        prices[row["stage"]]=row
    return json.loads(summary),prices


def summarize(record,root=RESULTS):
    entries=record["charges"]
    if len(entries)!=record["settled"]["number"]:
        raise ValueError("Incomplete accounting")
    totals=dict(wall=0.,cpu=0.,studies=0,cells=0,steps=0,repeated=0,generated_steps=0,
                diagnostic_wall=0.,diagnostics=0,sample=0.,probe_cpu_s=0.,failed_wall=0.)
    lost=[]
    failed=[]
    prices={}
    for i,row in enumerate(entries,1):
        stage,status=row["stage"],row["status"]
        if not re.fullmatch("[a-z][a-z0-9-]{0,60}@[a-f0-9]{40}",stage):
            raise ValueError("Invalid charge label")
        if status=="interrupted":
            if set(row)!={"stage","status"}:
                raise ValueError("Do not impute an unknown charge")
            lost.append(i)
            continue
        if status not in {"ok","failed","cancelled","timeout"}:
            raise ValueError("Unrecognized status")
        for k in ("wall","cpu"):
            x=row[k]
            if type(x) not in (int,float) or not isfinite(x) or x<0:
                raise ValueError("Invalid measured duration")
            totals[k]+=x
        if status!="ok":
            failed.append(i)
            totals["failed_wall"]+=row["wall"]
        elif "study" not in row:
            totals["diagnostics"]+=1
            totals["diagnostic_wall"]+=row["wall"]
        else:
            key=row["study"]
            if key not in prices:
                report,prices[key]=checked(key,root)
                totals["studies"]+=1
                for k in ("cells","steps"):
                    totals[k]+=report[k]
            r=prices[key].pop(stage,None)
            if not r or (r["watch_wall_s"],r["watch_cpu_s"])!=(row["wall"],row["cpu"]):
                raise ValueError("No unique matching charge at "+stage)
            for k in ("repeated","generated_steps","probe_cpu_s"):
                totals[k]+=r.get(k,0)
            parts=r.get("phases",[r])
            totals["sample"]+=sum(x["elapsed_s"] for x in parts if x["mode"]=="sample")
    if any(prices.values()):
        raise ValueError("Additional costs require a separate accounting")
    return dict(period=record["period"],attempts=len(entries),unknown=lost,failed=failed,**totals)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--collect",action="store_true")
    cli.add_argument("--period",help="Read a historical public cost index")
    a=cli.parse_args()
    p=json.loads(MANIFEST.read_bytes())
    key=a.period or p["id"]
    if not re.fullmatch(r"[a-z0-9_-]+",key) or (a.collect and a.period):
        cli.error("Use the live clock or one public index")
    record=collect(p,ROOT/".run"/key) if a.collect else json.loads((RESULTS/(key+".json")).read_bytes())
    if record["period"]!=key or (key==p["id"] and record["settled"]!=p["settled"]):
        raise ValueError("Accounting for another period or prefix")
    summary=summarize(record)
    print(json.dumps(record if a.collect else summary,sort_keys=True,indent=2,allow_nan=False))
