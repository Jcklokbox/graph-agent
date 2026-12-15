"""Read an unchanged policy. Evidence about one decision, not unchosen pay.

Only the observer knows the world coordinates. Shadow bids never
replace a real action or collect another bill. Ablating a remembered
sign edits this retrieval alone, not the action and refits that
would have followed a different history.
"""
from collections import Counter
from copy import copy

from transfer.mail import decision


def edit(history,bits,k,j):
    other=copy(history)
    other.past=history.past.copy()
    word=list(other.past[k-1])
    word[j]=-word[j]
    other.past[k-1]=tuple(word)
    return other.address(bits)


def meter(world,name,cls):
    if world.task!="letter":
        raise ValueError("Use the marked-history test")
    output=[]
    js,jt,jg,jh,jd=(world.order.index(i) for i in (0,1,2,3,6))
    sign_s,sign_t,pass_g,pass_h,pass_d=(1-2*world.offset[i] for i in (0,1,2,3,6))
    letter=24+(2*jd+int(pass_d>0))*12+jt
    weak=(world.delays[0],js,jg,pass_g,sign_s)
    strong=(world.delays[1],letter,jh,pass_h,sign_t)

    class Shadow(cls):
        def __init__(self,*args):
            super().__init__(*args)
            self.counter=Counter()
            output.append(self.counter)

        def step(self,x):
            i=self.steps
            if i<world.cut or i>=world.count-11:
                return super().step(x)
            k=world.duration[i]
            bits=self.signals(x)
            if not 1<=k<=self.horizon:
                self.counter["stale"]+=1
                return super().step(x)
            alt=next((r for r,w in enumerate(self.history.past,1) if w[jd]==-pass_d),None)
            if not alt:
                self.counter["no_sham"]+=1
                return super().step(x)
            if k==alt or self.history.past[k-1][jd]!=pass_d:
                raise ValueError("Not the most recent source")
            t=world.targets[i]
            if self.history.past[k-1][jt]!=sign_t*t:
                raise ValueError("Not the target")
            s,z,p=world.stream[i][0]
            q=world.queue[i]
            cats=["seen"]
            goal=None
            if i in world.events:
                cats.append("open")
                goal=decision(s,t,p,q,world.sign)
                if t==s:
                    cats.append("agree")
                elif world.sign*p!=t:
                    cats.append("keep" if q else "take")
            elif bits[jg]!=pass_g and bits[jh]==pass_h:
                goal=t
                cats.append("free")
                if t!=z and t!=world.previous[i]:
                    cats.append("away")
            active={(a.lag,a.column,a.gate,a.polarity,1 if a.price>0 else -1):a
                    for a in self.links}
            clean=weak in active and strong in active
            stats=self.counter
            stats["first_read"]+=i==world.cut
            stats["price_a"]+=weak in active
            stats["price_b"]+=strong in active
            stats["pair"]+=clean
            for c in cats:
                stats["n_"+c]+=1
            if goal is None:
                return super().step(x)
            state=self.rng.getstate()
            u=2*self.rng.random()
            self.rng.setstate(state)
            gain=self.gain(bits)
            def order(mark,bonus=gain):
                b=sum(a.quote(mark) for a in self.links)+bonus
                return 1 if u<1+self.bonus*((b>0)-(b<0)) else -1
            sig=self.history.address(bits)
            active0=order(sig)
            a=order(edit(self.history,bits,k,jt))
            b=order(edit(self.history,bits,alt,jt))
            c=order(sig,0.)
            real=super().step(x)
            if 2*real-1!=active0:
                raise ValueError("Wrong unmodified command")
            for category in cats[1:]:
                stats["actual_"+category]+=active0==goal
                stats["nogain_"+category]+=c==goal
                stats["flip_"+category]+=a!=active0
                stats["sham_"+category]+=b!=active0
                stats["opposed_"+category]+=active0==goal and a==-goal
                stats["both_"+category]+=clean
                if clean:
                    stats["good_"+category]+=active0==goal
                    stats["lead_"+category]+=abs(active[strong].price)>abs(active[weak].price)
            return real

    row=world.external(name,{name:Shadow})
    tally,=output
    if tally["first_read"]!=1:
        raise ValueError("Check first joint branch")
    common=("price_a","price_b","pair","stale","no_sham","n_seen","first_read")
    keys=("n","actual","nogain","flip","sham","opposed","both","good","lead")
    groups=("open","keep","take","agree","free","away")
    row["extra"]={k:tally[k] for k in (*common,*(f"{k}_{g}" for k in keys for g in groups))}
    return row
