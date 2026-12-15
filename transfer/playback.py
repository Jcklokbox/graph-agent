"""Replay one exposed history in the small package; no evaluator imports.

Usage from the unpacked root: python -B -m transfer.playback
The data file supplies one observation per line. No commands, laws,
opportunities or labels reach the controller, only the next frame.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from transfer.adaptive import Adaptive


def replay(folder,batched=False):
    spec=json.loads((folder/"trace.json").read_text())
    raw=(folder/"frames.txt").read_bytes()
    if sha256(raw).hexdigest()!=spec["frames"]:
        raise ValueError("Changed observations")
    frames=raw.decode("ascii").splitlines()
    if len(frames)!=spec["count"]+1:
        raise ValueError("Incomplete payment stream")
    def decode(line):
        return tuple(.5 if x=="." else int(x) for x in line)
    actor=Adaptive(spec["width"],2,spec["value_index"],spec["seed"],batched=batched)
    history=sha256()
    moments=[]
    for j,line in enumerate(frames[:-1]):
        action=actor(decode(line))
        history.update(bytes([48+action]))
        if j+1 in spec["ticks"]:
            report=actor.decision()
            if report["tick"]!=j+1 or report["action"]!=action:
                raise ValueError("Timing drift")
            moments.append(report)
    actor.learn(decode(frames[-1]))
    if actor.steps!=spec["count"] or history.hexdigest()!=spec["actions"]:
        raise ValueError("Action history failed replay")
    return moments


def show(notes):
    for note in notes:
        print(f'Step {note["tick"]}: action {note["action"]}  '
              f'P(1)={note["chance_of_one"]:.3f}  present={note["current"]:+.3f}  '
              f'future access={note["access"]:+.3f}')
        for t in note["terms"]:
            print(f'  {t["when"]}: {t["price"]:+.3f} x {t["reading"]}, lag {t["delay"]}')
            if t["partner"]:
                print(f'    together with {t["partner"]}: {t["together"]:+.3f} x '
                      f'{t.get("replacement",t["reading"])}')


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument("--batched",action="store_true")
    args=p.parse_args()
    show(replay(args.folder,args.batched))
    print("Matched the entire reference command sequence.")
