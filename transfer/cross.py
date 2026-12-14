"""Branch from the same paid state; change two cues and the current query.

No new query payout is supplied. Intervening commands earn the ordinary
action-independent filler outcomes. All branches are discarded. The
separate factual actor must reproduce its own choices exactly.
"""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from random import Random
from statistics import fmean
from time import process_time

from transfer.shelves import Shelves

FIELDS = ("earned","late","conflict","complete","both_tags","correct","tag_flip","agree_bits","branch_ticks")


class Cross(Shelves):
    def __init__(self,namespace,area,index,task,law):
        super().__init__(namespace,area,index,task,law)
        self.events = {self.words[c,i]:(c,i) for c in range(2) for i in range(2)}
        rounds = list(self.queries)
        self.checks = {}
        for j in (2*len(rounds)//3,len(rounds)-3):
            q = rounds[j]
            positions = [t for t in range(rounds[j-1]+1,q) if self.inputs[t] in self.events]
            if len(positions)!=(1 if task=="one" else 2):
                raise ValueError("Unknown intervention interval")
            u,v = positions[0],positions[-1]
            _,lane = self.events[self.inputs[v]]
            if u!=v and self.events[self.inputs[u]][1]==lane:
                raise ValueError("Coincident sources")
            self.checks[u] = v,q,lane
        extra = Random(sha256(f"{namespace}/{area}/{index}/{task}/extra".encode()).digest())
        self.extra = {t:self.neutral([extra.random() for _ in range(self.coins)]) for t in self.checks}

    @staticmethod
    def neutral(draw):
        return sum(x<.5 for x in draw)/len(draw) if draw else .5

    def change(self,model,paid,u,c,d,ask,insert=True):
        v,q,lane = self.checks[u]
        actor = deepcopy(model)
        def frame(raw,reward):
            return (*raw[:self.v],reward,*raw[self.v:])
        def word(t):
            if t==q:
                return self.words[7,ask]
            if t==v:
                return self.words[d,lane]
            if t==u:
                return self.words[c,1-lane]
            return self.inputs[t]
        actions = []
        if u==v and insert:
            x = frame(self.words[c,1-lane],paid)
            actor.learn(x)
            actions.append(actor.step(x))
            paid = self.extra[u]
        for t in range(u,q+1):
            x = frame(word(t),paid)
            actor.learn(x)
            actions.append(actor.step(x))
            if t<q:
                if t in self.queries:
                    raise ValueError("Another paid query intervened")
                paid = self.neutral(self.draws[t])
        return "".join(map(str,actions))

    def challenge(self,model,y,u):
        v,q,lane = self.checks[u]
        bills = y[self.v]
        cases = [self.change(model,bills,u,c,d,ask) for c,d,ask in product((0,1),repeat=3)]
        ask = self.queries[q][1]
        c,d = self.events[self.inputs[u]][0],self.events[self.inputs[v]][0]
        reference = cases[4*c+2*d+ask] if u!=v else self.change(model,bills,u,c,d,ask,insert=False)
        return dict(u=u,actual=reference,edits=cases)

    def evaluate(self,paid,edits):
        if len(edits)!=len(self.checks):
            raise ValueError("Incomplete interventions")
        complete,both,proper,flips,agreement = [],[],[],[],[]
        ticks = 0
        for u,row in zip(self.checks,edits,strict=True):
            v,q,lane = self.checks[u]
            if row["u"]!=u or len(row["edits"])!=8 or row["actual"]!=paid[0][u:q+1]:
                raise ValueError("No unchanged reference")
            if u!=v:
                c,d = self.events[self.inputs[u]][0],self.events[self.inputs[v]][0]
                if row["actual"]!=row["edits"][4*c+2*d+self.queries[q][1]]:
                    raise ValueError("Inconsistent unedited case")
            correct = []
            for (c,d,ask),option in zip(product((0,1),repeat=3),row["edits"],strict=True):
                if len(option)!=q-u+1+(u==v) or any(not 0<=int(x)<self.k for x in option):
                    raise ValueError("Wrong branch length or action")
                ticks += len(option)
                wanted = d if self.law=="recent" or ask==lane else c
                correct.append(int(option[-1])==self.actions[wanted])
                if c==d:
                    agreement.append(correct[-1])
                else:
                    proper.append(correct[-1])
            complete.append(all(correct))
            for ix in (2,4):
                both.append(all(correct[ix:ix+2]))
                flips.append(row["edits"][ix][-1]!=row["edits"][ix+1][-1])
        return dict(complete=100*fmean(complete),both_tags=100*fmean(both),correct=100*fmean(proper),
                    tag_flip=100*fmean(flips),agree_bits=100*fmean(agreement),branch_ticks=ticks)

    def external(self,name,roster,saved=None):
        if saved is None:
            world,edits = self,[]
            subject = roster[name](6,self.k,self.v,self.seed)
            class Instrument:
                tick = 0
                def step(self,x):
                    return subject.step(x)
                def learn(self,y):
                    self.tick += 1
                    if self.tick in world.checks:
                        start = process_time()
                        edits.append(world.challenge(subject,y,self.tick))
                        world.probe_cpu += process_time()-start
                    subject.learn(y)
            row = self.life(Instrument())
            row["tapes"] = dict(paid=row["tapes"],edits=edits)
        else:
            row = self.life(saved=saved["paid"])
            row["tapes"] = saved
        row["extra"] = {}
        row["score"].update(self.evaluate(**row["tapes"]))
        return row
