"""What did the table know at the fork? Offline readout on its own paid history.

The scorer may identify a slot or a grouping and read the row the policy
already has. It cannot provide a missing payment, alter history, or
estimate the income a different policy would earn. Restrict to tapes
with the correct return key. Report coverage separately. No rollout.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import fmean

from graph_agent.revisit import _ties
from transfer.cycle import Cycle
from transfer.panel import panel
from transfer.study import METHODS


def readout(page, cues, role):
    def names_group(key):
        if role == "free":
            return key in cues
        if role == "joint":
            return (len(key)==2 and key[0] in cues
                    and set(key[1]) == {(0,1),(1,0)})
        raise ValueError("Only free and joint in this diagnostic")

    lead = 0.
    best, picked = None, page.all
    gain_true, forced = -float("inf"), None
    for key, (x,y) in page.groups.items():
        gain = x.fit+y.fit-max(page.all.fit,x.passive+y.passive)
        now = y if key in page.old else x
        if gain > lead+1e-12:
            lead, best, picked = gain, key, now
        if names_group(key) and gain > gain_true+1e-12:
            gain_true, forced = gain, now
    if forced is None:
        raise ValueError("No matching stored grouping")
    return best is not None and names_group(best), picked.scores(), forced.scores()


def replay(world, method, data, path=2):
    """Prefix replay for just the designated key. Check every subsequent choice."""
    f = world.field
    moves, bills = data["tapes"][path]
    words, marks, prices = [], [], []
    for j,leg in enumerate(world.raw[:-1]):
        start = len(words)
        labels = list(leg.frames)
        labels[-1] = 12 + f.routing[int(moves[start+leg.fork])]
        for k,label in enumerate(labels):
            tick = len(words)
            words.append(world.encode(f.frames[label],world.side[tick]))
            prices.append(bills[j] if k==leg.bill else leg.values[k])
            marks.append(j if k==leg.fork else None)
    if len(words) != len(moves):
        raise ValueError("Unmatched path")

    table = METHODS[method](6,f.spec.actions,world.v,f.seed)
    for check in table.attempts:
        table.drop = table.select(words[:check])
        if table.drop is not None:
            break
    if table.mask != world.direction:
        return None
    if check>world.when[world.one]:
        raise ValueError("Late pooling")
    events = {}
    _,a,b = world.law.split("_")
    paid_slot = int(f.mode != "early")
    for t,(raw,y,move,j) in enumerate(zip(words,prices,moves,marks,strict=True)):
        if j is not None:
            key,scores = table.read(raw)
            if t>=check and int(move) not in _ties(scores):
                raise ValueError("Chosen arm was not competitive")
            if j>=world.one and world.affected[j]:
                cues = {table.key(world.encode(f.frames[q],0))[0] for q in (0,1)}
                pages = [table.pages[key,k] for k in (0,1)]
                live = int(pages[1].advantage > pages[0].advantage)
                active = b if j<world.two else a
                known, ordinary, grouping = readout(pages[live], cues, active)
                _, timing, both = readout(pages[paid_slot], cues, active)
                if _ties(ordinary) != _ties(scores):
                    raise ValueError("Original readout mismatch")
                best = world.want[path][j]
                def hit(s):
                    return (best in _ties(s))/len(_ties(s))
                events[j] = (int(move)==best, paid_slot==live, known, hit(ordinary),
                             hit(timing), hit(grouping), hit(both))
        else:
            key,_ = table.key(raw)
        table.trail.append((key,int(move),y))
    def phase(period):
        tail = [v for j,v in events.items() if j in world.spans[period]][-16:]
        if len(tail)!=16:
            raise ValueError("Truncated tail")
        return [100*fmean(x) for x in zip(*tail,strict=True)]
    return phase(1),phase(2)


def report(path, methods):
    plan, rows = panel(path)
    print("order table stage n attempts actual slot rule expected only_slot only_rule both")
    for law in plan["laws"]:
        for m in methods:
            attempts = 0
            stats = []
            for (area,i,t,l,actor),data in rows.items():
                if (l,actor)!=(law,m):
                    continue
                attempts += 1
                w = Cycle(plan["namespace"],area,i,t,l)
                out = replay(w,m,data)
                if out is not None:
                    for side,v in enumerate(out):
                        if v[0] != data["score"][("switch","returned")[side]]:
                            raise ValueError("Different outcome")
                    stats.append(out)
            if not attempts or not stats:
                raise ValueError("No usable tapes")
            for k,stage in enumerate(("switch","return")):
                print(law,m,stage,len(stats),attempts,
                      *(round(fmean(v),2) for v in zip(*(x[k] for x in stats),strict=True)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("path",type=Path)
    cli.add_argument("methods",nargs="+")
    report(**vars(cli.parse_args()))
