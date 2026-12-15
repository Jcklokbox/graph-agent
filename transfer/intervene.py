"""Shadow two current-action edits on paid histories; no simulated next action."""
from random import Random
from statistics import fmean
from time import process_time

from transfer.freight import advantage
from transfer.rekey import SerialBook
from transfer.retarget import Retarget
from transfer.reroute import Reroute


class Coin(Random):
    def random(self):
        self.last=super().random()
        return self.last


class Log(SerialBook):
    def quote(self,word):
        q=super().quote(word)
        self.active=q.active
        return q


def intervene(w,name,cls):
    if cls is not Retarget:
        raise ValueError("Only the current reference")
    source=[]
    class Readout(Reroute):
        book_type=Log

        def __init__(self,d,n,v,seed):
            super().__init__(d,n,v,seed)
            self.rng=Coin(seed)
            self.readings=bytearray()
            source.append(self)

        def deferred(self,address):
            return Retarget.deferred(self,address)

        def step(self,x):
            action=super().step(x)
            d=self.last_decision
            def command(delta):
                result=d.current+(d.delayed+delta)+d.access
                mean=advantage(result,.96 if self.quote.active else self.bonus)
                return int(2*self.rng.last<1+mean)
            if command(0.)!=action:
                raise ValueError("Cannot reproduce current command")
            flags=0
            if not self.book.active:
                for drop in (False,True):
                    flags|=(command(self.alter(self.pending[2],drop))!=action)<<int(drop)
            self.readings.append(flags)
            return action
    row=w.external(name,{name:Readout})
    start=process_time()
    actor,=source
    if len(actor.readings)!=w.count:
        raise ValueError("Wrong action count")
    state=w.start
    marks=[]
    for j,letter in enumerate(row["tapes"][0][:w.off+512]):
        a=2*int(letter)-1
        g,h=state[0],state[4]
        conflict=g!=h and w.wires["same"][j][h]!=w.wires["both"][j][h]
        signed=a*(w.targets[j] if h else w.stream[j][0][0])
        flags=actor.readings[j]
        marks.append((conflict,signed,flags&1,flags>>1))
        state=w.advance(j,a,state)
    for label,at in (("switch",w.on),("return",w.off)):
        subset=[z for z in marks[at:at+512] if z[0]]
        for key,col in (("reroute",2),("discard",3)):
            for action,sign in (("fix",-1),("harm",1)):
                row["extra"][label+"_"+key+"_"+action]=100*fmean(z[col] and z[1]==sign for z in subset)
    w.probe_cpu+=process_time()-start
    return row
