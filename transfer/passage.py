"""One history: stable, replacement, occasion-dependent, back to stable.

A paired control keeps the original price throughout. A second one
keeps the replacement through the conditional span. No new signs,
no grant of context, reset, intervention or handoff to the actor.
"""
from transfer.contradiction import local
from transfer.switchboard import Switchboard
from transfer.joint import describe
from transfer.overlay import consider
from transfer.reassign import Search
from transfer.switchboard import PLAN as OLD
from transfer.visible import Preview,preview


FIELDS=tuple("expected earned cash trained initial early next global global_clash global_edit switch warm late conflict negative positive edits clash pairs flips false sole back recover returned return_clash return_edit".split())
PLAN=dict(OLD,namespace="opportunity:open:passage-1",domain="passage",
          laws=("same","positive","negative","other"),fields=FIELDS)


class Passage(Switchboard):
    count=9472
    laws=PLAN["laws"]

    def __init__(self,namespace,area,i,task,law):
        super().__init__(namespace,area,i,task,law)
        if len(self.tickets)<704:
            raise ValueError("Incomplete history")
        self.conditional=self.tickets[320]
        self.back=self.tickets[544]
        self.probe_at=tuple(self.tickets[k-1] for k in (160,320,544,704))

    def display(self,state,row,u,c,pay):
        # Using the current k as a key makes the raw code ± the
        # desired choice of argument on every conflict. Use the
        # preceding reading instead, also observed but unrelated.
        return super().display(state,row,u,c*state[2],pay)

    def price(self,j):
        if self.law=="same" or j<self.opening or j>=self.back:
            return "same"
        return "other" if j<self.conditional else self.law

    def split(self,other):
        return self.opening if other=="same" else self.conditional

    def record(self,period,reports):
        _,basic,switched,after=reports
        means=dict(initial=period(96,160),early=period(160,208),next=period(208,272),
                   global_clash=period(272,320,True),global_edit=basic["clash"],
                   switch=period(320,384),warm=period(384,448),late=period(448,544),
                   conflict=period(448,544,True),negative=period(448,544,True,-1),
                   positive=period(448,544,True,1),back=period(544,592),recover=period(592,656),
                   returned=period(656,704),return_clash=period(656,704,True),
                   return_edit=after["clash"])
        means["global"]=period(272,320)
        means.update(switched)
        return means


class Combined(Search):
    """First try one local global revision. Then one conditional leaf."""
    def fit(self):
        pair=super().fit()
        if len(self.rows)<=3*(self.horizon-1):
            return pair
        data=describe(self.rows,self.horizon)
        old=local(data,pair,self.width,32)
        return consider(data,old,self.width,True,preview(self.mapping))


class Crossover(Preview):
    bank=Combined
