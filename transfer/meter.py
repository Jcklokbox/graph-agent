"""Read-only audit of the bid actually used, keeping forked probes separate."""
from collections import Counter


def metered(world,name,cls):
    bills=[]
    class Audit(cls):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.usage=Counter()
            bills.append(self.usage)

        def step(self,x):
            a=super().step(x)
            self.usage[self.quote.basis if self.quote.active else "unsupported"]+=1
            self.usage["tv_slow"]+=.5*abs(self.used-self.slow_mean)
            self.usage["tv_fast"]+=.5*abs(self.used-self.fast_mean)
            self.usage["both"]+=bool(self.slow_mean and self.fast_mean)
            self.usage["disagree"]+=self.slow_mean*self.fast_mean<0
            self.usage["grouped"]+=getattr(self.book,"subset",None) is not None
            return a
    row=world.external(name,{name:Audit})
    life=sum(bills,Counter())
    reasons=("ordinary","command","marker","return","unsupported","letter")
    if sum(life[k] for k in reasons)!=row["score"]["turns"]:
        raise ValueError("Missing or duplicated real decision")
    if life["disagree"]>life["both"]:
        raise ValueError("Unpaired bids")
    row["extra"].update({k:life[k] for k in (*reasons,"tv_slow","tv_fast","both","disagree","grouped")})
    return row
