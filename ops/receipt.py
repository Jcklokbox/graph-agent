"""Bind a normal completed open make+sample to its existing checked receipts.

One ordinary fresh run at a time. Interrupted/mixed-source or repeated
work stays explicit: do not hide a restart behind a clean cost file.
"""
from hashlib import sha256
import json
import math
import re

from field_panel import watch


def bill(folder,name,head,digest,steps,cells):
    if not re.fullmatch("[a-z0-9_-]+",name) or not re.fullmatch("[a-f0-9]{40}",head):
        raise ValueError("Invalid public study or revision")
    requests=sorted(folder.glob("job-*/start.json"))
    matches=[]
    for path in requests:
        request=watch.read(path)
        args=request["command"][1:]
        if args[:4]==["-B","-m","transfer.study",name]:
            matches.append((path,request))
    if len(matches)!=1 or matches[0][0]!=requests[-1]:
        raise ValueError("Use a separate cost audit for a retry or an earlier job")
    path,request=matches[0]
    stage=request["stage"]
    if (not re.fullmatch("[a-z][a-z0-9-]{0,60}@"+head,stage)
        or request["command"][1:]!=["-B","-m","transfer.study",name,"checked"]
        or request["plan"]!=watch.digest(watch.read(folder/"plan.json"))):
        raise ValueError("No matching checked run from this revision")
    end=watch.read(path.parent/"end.json")
    if end["status"]!="ok" or end["code"]!=0:
        raise ValueError("Incomplete attempt")
    logs=(path.parent/"log.txt").read_text().splitlines()
    records=[json.loads(line) for line in logs if line.startswith("{")]
    if len(records)!=3 or not logs[-1].startswith("{"):
        raise ValueError("Missing phase receipts")
    first,second,row=records
    if row.get("phases")!=records[:2] or row.get("repricing_passes")!=2:
        raise ValueError("Phase records disagree")
    for r,mode in zip(records,("make","sample","checked"),strict=True):
        if (r["mode"]!=mode or r["revision"]!=head or r["study"]!=name
                or r["summary_sha256"]!=digest or r["repriced_steps"]!=steps):
            raise ValueError("Inconsistent study or source")
        if not (math.isfinite(r["elapsed_s"]) and 0<=r["elapsed_s"]<=end["wall_s"]):
            raise ValueError("Invalid measured time")
    if (first["made"]!=cells or first["generated_steps"]!=steps or first["repeated"] or second["made"]
            or not 0<second["repeated"]<=cells or not 0<second["generated_steps"]<=steps
            or row["made"]!=cells or row["repeated"]!=second["repeated"]):
        raise ValueError("Not a fresh complete run with an action check")
    for k in ("generated_steps","elapsed_s","probe_cpu_s"):
        if row[k]!=first[k]+second[k]:
            raise ValueError("Incorrect phase totals")
    return dict(row,watch_wall_s=end["wall_s"],watch_cpu_s=end["cpu_s"],stage=stage,cap_s=request["cap_s"])


def capture(folder,output,name,head):
    from transfer.study import PLANS,canonical,environment,install
    from transfer.panel import panel
    if name not in PLANS or not re.fullmatch("[a-z0-9_-]+",name):
        raise ValueError("Use a registered open study name")
    source=folder/"data"/name
    if (source/"lock.json").read_bytes()!=canonical(environment(PLANS[name])):
        raise ValueError("Environment or source drift, archive before editing")
    plan,cases=panel(source)
    raw=(source/"summary.json").read_bytes()
    summary=json.loads(raw)
    if summary["plan"]!=plan or len(cases)!=summary["cells"]:
        raise ValueError("Inconsistent evidence")
    cost=bill(folder,name,head,sha256(raw).hexdigest(),summary["steps"],len(cases))
    data=(json.dumps([cost],indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    pairs=[(output/(name+".json"),raw),(output/(name+"-cost.json"),data)]
    if any(path.is_symlink() or path.exists() and path.read_bytes()!=payload for path,payload in pairs):
        raise ValueError("Existing result differs; retain both records separately")
    for path,payload in pairs:
        install(path,payload)
    print("Local only: review and save",name,"summary and cost",cost["summary_sha256"])
