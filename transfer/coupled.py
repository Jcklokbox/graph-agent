"""Replay two command-dependent records. No world or policy labels needed.

The illustrative edit is read from the stored input, not from
the answer. The edit's action never feeds the next actual frame.
"""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from transfer.frontier import Frontier


NAMES=("positive_stay","positive_turn")


def unpack(line):
    return tuple(.5 if x=="." else int(x) for x in line)


def replay(folder,name,fast=False):
    if name not in NAMES:
        raise ValueError("Not a registered file")
    setup=json.loads((folder/(name+".json")).read_text())
    raw=(folder/(name+".txt")).read_bytes()
    if sha256(raw).hexdigest()!=setup["frames"]:
        raise ValueError("Observations changed")
    frames=raw.decode("ascii").splitlines()
    if len(frames)!=setup["count"]+1:
        raise ValueError("Invalid frame count")
    a=Frontier(setup["width"],2,setup["value_index"],setup["seed"],batched=fast)
    commands=sha256()
    notes={}
    for n,row in enumerate(frames[:-1],1):
        if n==setup["tick"]:
            q=deepcopy(a)
            q(unpack(setup["other"]))
            notes["fixed"]=q.decision()
        actual=a(unpack(row))
        commands.update(bytes([48+actual]))
        if n==setup["tick"]:
            notes["paid"]=a.decision()
    a.learn(unpack(frames[-1]))
    if (a.steps!=setup["count"] or commands.hexdigest()!=setup["actions"]
            or len(notes)!=2):
        raise ValueError("Different commands or missing comparison")
    return notes


def show(name,notes):
    print(name)
    for label,bid in notes.items():
        print(f'  {label:5}: step {bid["tick"]}, action {bid["action"]}, '
              f'P(1)={bid["chance_of_one"]:.3f}, current {bid["current"]:+.3f}, '
              f'future {bid["access"]:+.3f}')
        switches=[q for q in bid["terms"] if "switch" in q]
        if not switches:
            print("         No conditional split in the selected price.")
        for q in switches:
            f=q["next"]
            print(f'         Next sensor[{q["switch"]}], forecast for commands [0,1]: {f}')
            for value,case in enumerate(q["cases"]):
                print(f'           {value}: {case["coefficient"]:+.3f} x {case["reading"]}')


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--folder",type=Path,default=Path(__file__).resolve().parents[1])
    cli.add_argument("--batched",action="store_true")
    args=cli.parse_args()
    for n in NAMES:
        show(n,replay(args.folder,n,args.batched))
    print("Matched both complete action digests.")
