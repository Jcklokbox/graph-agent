"""A paid counterfactual: same realized tape, opposite causal structures.

In the externally driven world, the target's state is a fixed function
of visit number taken from a separate reference life, not a command by
the subject in that world. No reference, future price or alternative
bill is passed to any learner. Each branch is charged from birth.
"""
from statistics import fmean

from transfer.orchard import Orchard, gaps
from transfer.shelves import check_twins

FIELDS = ("signal","delivered","live_first","copy_first","joint_first",
          "joint_late","live_gap","copy_gap","passive_debt","live_cost",
          "copy_cost","first_change","late_live","late_copy","earned")


class Yoke(Orchard):
    """Each case contains paired original, CH and HH branches: six lives."""

    def __init__(self,namespace,area,index,task,law):
        if task!="pulse" or law!="paired":
            raise ValueError("Wrong intervention")
        super().__init__(namespace,area,index,"release","same")
        # Even free horizon after two actions: C is strictly optimal
        # after H in the active world. Passive H is strictly optimal.
        self.j = self.cut + (len(self.sites)-self.cut)%2
        self.law = law

    def branch(self,constructor,saved,pulse,script):
        if (constructor is None)==(saved is None):
            raise ValueError("Need live actions or a record, not both")
        n = len(self.draws)
        actor = None if saved is not None else constructor(6,self.k,self.v,self.seed)
        if saved is not None and (len(saved)!=3 or len(saved[0])!=n or len(saved[1])!=2*n):
            raise ValueError("Partial intervention history")
        actions,bills,proposed = [],[],[]
        moves,rates,ceiling,fees,received = [],[],[],[],[]
        def frame(t,pay):
            raw = self.words[self.words_at[t]]
            return (*raw[:self.v],pay,*raw[self.v:])
        x = frame(0,.5)
        for t in range(n):
            a = actor.step(x) if actor is not None else int(saved[0][t])
            if type(a) is not int or not 0<=a<self.k:
                raise ValueError("Invalid action")
            site = self.words_at[t]
            if site:
                price = 80 if a==self.favorites[site] else 30
            else:
                i = len(moves)
                if pulse is not None and i in (self.j,self.j+1):
                    fixed = pulse if i==self.j else self.h
                    if actor is not None:
                        proposed.append(str(a))
                        # The physical command is changed *before* execution.
                        # These notebooks remember exactly the executed action.
                        page,bid = actor.pending
                        if bid!=a:
                            raise ValueError("Unknown actuator")
                        actor.pending = page,fixed
                        a = fixed
                    else:
                        bid = int(saved[2][i-self.j])
                        if a!=fixed or not 0<=bid<self.k:
                            raise ValueError("Missing forced action")
                        proposed.append(str(bid))
                previous = self.h if i==0 else (moves if script is None else script)[i-1]
                price = self.before[previous][a]
                ceiling.append(self.before[previous][self.h])
                moves.append(a)
                rates.append(price)
                received.append(self.bill(t,price))
            units = self.bill(t,price)
            pay = units/(self.coins or 100)
            actions.append(str(a))
            bills.append(units)
            fees.append(pay)
            x = frame(t+1,pay)
            if actor is not None:
                actor.learn(x)
        history = ["".join(actions),bytes(bills).hex(),"".join(proposed)]
        if saved is not None and history!=saved:
            raise ValueError("History drift")
        return history,dict(moves=moves,prices=rates,upper=ceiling,actual=received,income=100*fmean(fees))

    def external(self,name,roster,saved=None):
        raw,out={},{}
        for pulse,command in (("free",None),("CH",self.c),("HH",self.h)):
            for world in ("live","copy"):
                key = world+pulse
                frozen = None if world=="live" else out["livefree"]["moves"]
                prev = saved[key] if saved is not None else None
                constructor = None if saved is not None else roster[name]
                raw[key],out[key] = self.branch(constructor,prev,command,frozen)
        if saved is not None and raw!=saved:
            raise ValueError("Incomplete six-way branch")
        score = self.evaluate(raw,out)
        return dict(tapes=raw,score=score,probes=[],extra={})

    def evaluate(self,raw,out):
        if raw["livefree"]!=raw["copyfree"]:
            raise ValueError("Unperturbed worlds are observationally different")
        j,k = self.j,self.j+2
        reference = out["livefree"]["moves"]
        first,second = self.sites[j],self.sites[j+1]
        branch = "HH" if reference[j]==self.c else "CH"
        for pulse in ("CH","HH"):
            a,b = raw["live"+pulse],raw["copy"+pulse]
            for record in (a,b):
                if (record[0][:first]!=raw["livefree"][0][:first] or
                        record[1][:2*first]!=raw["livefree"][1][:2*first] or
                        len(record[2])!=2 or record[2][0]!=str(reference[j])):
                    raise ValueError("Divergent initial history")
            cut=check_twins((a[0],bytes.fromhex(a[1])),(b[0],bytes.fromhex(b[1])))
            if cut<=second or a[2]!=b[2] or a[1][:2*second]!=b[1][:2*second]:
                raise ValueError("Difference before second charge")
            if pulse!=branch and a[1][:2*(second+1)]!=b[1][:2*(second+1)]:
                raise ValueError("Placebo pulse changed the second bill")
        def effect(world,field):
            return out[world+"CH"][field][j+1]-out[world+"HH"][field][j+1]
        if effect("live","prices")!=50 or effect("copy","prices")!=0 or effect("copy","actual")!=0:
            raise ValueError("Bad intervention contrast")
        live,ghost = out["live"+branch],out["copy"+branch]
        if len(live["moves"][k:])%2 or abs(live["prices"][j+1]-ghost["prices"][j+1])!=50:
            raise ValueError("Missing discriminating pulse")
        loss = gaps(self.before,self.h,live["moves"][k:])
        def passive(z):
            return [a-b for a,b in zip(z["upper"][k:],z["prices"][k:],strict=True)]
        null = passive(ghost)
        live_good = fmean(loss[-16:])<=5
        copy_good = fmean(null[-16:])<=5
        same = live["actual"][j+1]==ghost["actual"][j+1]
        x,y = live["moves"][k],ghost["moves"][k]
        if same and x!=y:
            raise ValueError("Unexplained command difference")
        def cost(z):
            return sum(out["livefree"]["prices"][j:])-sum(z["prices"][j:])
        return dict(signal=100*effect("live","actual")/(self.coins or 100),
                    delivered=100*(not same),first_change=100*(x!=y),
                    live_first=100*(x==self.c),copy_first=100*(y==self.h),
                    joint_first=100*(x==self.c and y==self.h),
                    live_gap=fmean(loss),copy_gap=fmean(null),
                    late_live=100*live_good,late_copy=100*copy_good,
                    joint_late=100*(live_good and copy_good),
                    passive_debt=fmean(passive(out["copyfree"])),
                    live_cost=cost(live),copy_cost=cost(ghost),
                    earned=fmean(z["income"] for z in out.values()),turns=6*len(self.draws))
