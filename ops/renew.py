"""Locally prepare a new externally authorized period on this research line.

Never authorizes, pushes, schedules or launches. The coordinator keeps
the random draw, material and original mandate outside the checkout.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import re
from time import time


def window(data,ticket,utc):
    first,last=utc(ticket["start"]),utc(ticket["end"])
    if not utc(data["start"])<=first<last<=utc(data["until"])-data["reserve_seconds"]:
        raise ValueError("Review window outside the mandate")
    if not first.is_integer() or not last.is_integer() or not re.fullmatch("[0-9a-f]{64}",ticket["digest"]):
        raise ValueError("Require whole UTC seconds and a SHA-256 commitment")
    return first,last


def bounds(data,root,now,utc,outcome):
    """Check the v2 outside timing assertion, not actual independence."""
    name=data["id"]
    if data["blocks"]!=[name] or list(data["review"])!=[name]:
        raise ValueError("One external review record required")
    ticket=data["review"][name]
    mode=ticket["status"]
    body=(root/data["record"]).read_text().splitlines()
    if body.count(f"## Opening {name}")!=1:
        raise ValueError("Record the new opening decision once in the active record")
    if mode=="missed" and not ticket.get("reason","").strip():
        raise ValueError("Missing reason for missed review")
    if "digest" not in ticket:
        if mode!="missed" or set(ticket)!={"status","reason"}:
            raise ValueError("A missing draw cannot provide coverage")
        return
    first,last=window(data,ticket,utc)
    if mode=="open":
        if data["state"]=="closed":
            raise ValueError("Mark a missed review explicitly on closure")
        if now>=last:
            print(name,"review overdue, do not claim coverage")
        return
    if mode=="missed" and "nonce" not in ticket:
        return
    offset,nonce=ticket["offset"],ticket["nonce"]
    claim=f"ga-review-v2/{name}/{ticket['start']}/{ticket['end']}/{offset}/{nonce}"
    if (type(offset) is not int or not 0<=offset<last-first
        or not re.fullmatch("[0-9a-f]{32}",nonce)
        or sha256(claim.encode("ascii")).hexdigest()!=ticket["digest"]):
        raise ValueError("Draw does not match registration")
    if mode=="missed":
        return
    ready=utc(ticket["ready"])
    answered=utc(ticket["answered"])
    if (not first+offset<=ready<last or not ready<=answered<=min(now,utc(data["until"]))
            or body.count(f"### Review {name} · {mode}")!=1):
        raise ValueError("Bad timing or missing unique review entry")
    if mode=="unspent":
        if "next_spend" in ticket or type(ticket.get("complete")) is not bool or data["state"]!="closed":
            raise ValueError("Only report unspent at closure, not as early")
    elif utc(ticket["next_spend"])>min(now,utc(data["until"])) or outcome(ticket)!=mode:
        raise ValueError("Incorrect review status")


def fixed(data):
    """Mutable: status, actual times, scientific receipts, closure."""
    ticket=data["review"][data["id"]]
    return [*(data[k] for k in ("protocol","id","anchor","branch","product","start","until","exposure",
                                "save_seconds","reserve_seconds","record","blocks")),
            *(ticket.get(k) for k in ("digest","start","end"))]


def check(data,head,git):
    previous=json.loads(git("show",f"{data['anchor']}:ops/period.json"))
    if previous["state"]!="closed" or data["id"]==previous["id"] or previous["product"]!=data["product"]:
        raise ValueError("A new period requires a different ID and a closed anchor")
    commits=git("rev-list","--first-parent","--reverse",f"{data['anchor']}..{head}","--","ops/period.json").splitlines()
    if not commits or git("rev-parse",commits[0]+"^")!=data["anchor"]:
        raise ValueError("Missing registration on top of anchor")
    original=json.loads(git("show",commits[0]+":ops/period.json"))
    if fixed(original)!=fixed(data) or original["state"]!="active":
        raise ValueError("Period limits or review commitment changed")
    first=original["review"][data["id"]]
    if first["status"]!=("open" if "digest" in first else "missed"):
        raise ValueError("Missing initial review status")
    if first["status"]=="open":
        from ops.period import utc
        if int(git("show","-s","--format=%ct",commits[0]))>=utc(first["start"]):
            if data["review"][data["id"]]["status"]!="missed":
                raise ValueError("Late registration: mark the draw missed")


def successor(old,head,identifier,start,until,reserve,ticket):
    if old["state"]!="closed" or old["exposure"]!="open-only" or old["id"]==identifier:
        raise ValueError("No automatic renewal of an active clock or a missing exposure")
    if not re.fullmatch("[a-z][a-z0-9-]{1,55}",identifier):
        raise ValueError("Use a fresh short identifier")
    return dict(protocol=2,id=identifier,branch=old["branch"],anchor=head,product=old["product"],
                start=start,until=until,reserve_seconds=reserve,save_seconds=old["save_seconds"],
                exposure="open-only",state="active",record=old["record"],
                blocks=[identifier],review={identifier:ticket})


def main():
    from ops import period
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--id",required=True)
    cli.add_argument("--start",required=True)
    cli.add_argument("--until",required=True)
    cli.add_argument("--reserve",type=int,default=1800,help="closure reserve in seconds")
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--review",nargs=3,metavar=("FROM","TO","DIGEST"))
    group.add_argument("--missed",metavar="REASON")
    cli.add_argument("--write",action="store_true",help="write local manifest only after reading live remote")
    args=cli.parse_args()
    try:
        old=json.loads(period.MANIFEST.read_bytes())
        head,dirty=period.inspect(old,args.write)
        if dirty:
            raise ValueError("Use a clean checkout and a new clock")
        if args.review:
            a,b,digest=args.review
            ticket=dict(status="open",digest=digest,start=a,end=b)
            if period.utc(a)<=time():
                raise ValueError("Register before the external review window")
        else:
            ticket=dict(status="missed",reason=args.missed)
        new=successor(old,head,args.id,args.start,args.until,args.reserve,ticket)
        if (period.ROOT/".run"/args.id).exists():
            raise ValueError("Existing clock; do not reuse identifiers")
        if args.review:
            window(new,ticket,period.utc)
        period.budget(new,args.until,time())
        # Review and opening are validated again on the registered commit.
        if args.missed is not None and not args.missed.strip():
            raise ValueError("Record why no outside draw was possible")
        print(json.dumps(new,indent=2))
        if args.write:
            path=period.MANIFEST
            tmp=path.with_suffix(".tmp")
            with tmp.open("x") as f:
                f.write(json.dumps(new,indent=2)+"\n")
            tmp.replace(path)
            print("LOCAL ONLY. Add a single opening decision under:", "## Opening",args.id)
            print("Check the diff, publish once with the manifest; verify the actual remote before dispatch.")
    except (OSError,ValueError,KeyError,TypeError) as err:
        cli.error(str(err))


if __name__=="__main__":
    main()
