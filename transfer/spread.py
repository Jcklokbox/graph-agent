"""Does the same physical switch still deserve the same payment?

In Narrow the extra opportunity pays for the sacrifice. In Wide it
does not. The optimal refusal can therefore conflict with the same
unpriced shortcut even though the ordering of the offers is unchanged.
"""
from transfer.mail import Mail,PLAN as BASIC,verify_mail


PLAN=dict(BASIC,namespace="junction:open:spread-3",domain="spread",
          tasks=("narrow","wide"),calendars=tuple(range(8)),
          fields=(*BASIC["fields"],"spend","decline"))


class Spread(Mail):
    def __init__(self,namespace,area,i,task,law):
        if task not in PLAN["tasks"]:
            raise ValueError("Unrecognized spread")
        super().__init__(namespace,area,i,"letter",law)
        self.task=task

    def prices(self,i):
        return (23,27) if self.task=="narrow" else (18,32)

    def value(self,i,s,t,p,q):
        a,b=self.prices(i)
        price=2*(b+a if s==t else b-a)
        if not q and price<a:
            return self.sign*p
        return t

    def extra(self,i,opened,other):
        a,b=self.prices(i+2)
        return max(a*opened,b*other)

    def report(self,tapes,rates):
        offers=[(i,self.sign*self.stream[i][0][2]) for i in sorted(self.events)
                if not self.queue[i] and self.targets[i]!=self.stream[i][0][0]
                and self.sign*self.stream[i][0][2]!=self.targets[i]]
        bought=sum(2*int(tapes[0][i])-1==p for i,p in offers)
        return dict(spend=100*bought/len(offers),decline=100*(len(offers)-bought)/len(offers))


def verify_spread(root,plan,key):
    return verify_mail(root,plan,key,Spread)
