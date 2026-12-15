"""A free physical rule from birth can later become a paid condition.

The diagnostic edits the command that opens access, not the executed
commands in a paid history. Under the active rule, changing that sign
reverses the value of the condition **if** access is granted.
"""
from itertools import product

from transfer.invite import SIGNS,fraction
from transfer.switchboard import Switchboard,PLAN as ORIGINAL
from transfer.visible import Preview,PreviewSearch


NEW=("paired_agree","paired_conflict","changed_conflict")
PLAN=dict(ORIGINAL,namespace="opportunity:open:agency-1",domain="agency",
          tasks=("passive","active"),fields=(*ORIGINAL["fields"],*NEW))


class Agency(Switchboard):
    def __init__(self,namespace,area,i,task,law):
        super().__init__(namespace,area,i,"test",law)
        if task not in PLAN["tasks"]:
            raise ValueError("Unknown physical role")
        self.controlled=task=="active"

    def display(self,state,row,u,c,pay):
        return super().display(state,row,u,c*state[2],pay)

    def later(self,c,a):
        return c*a if self.controlled else c

    def audit_price(self,answers,correct):
        both=[[],[]]
        flips=[]
        for k,u,c in product(SIGNS,repeat=3):
            keys=((-1,k,u,c),(1,k,u,c))
            both[k!=u].append(all(correct[key] for key in keys))
            if k!=u:
                flips.append(answers[(1,*keys[0])]!=answers[(1,*keys[1])])
        return dict(zip(NEW,map(fraction,[*both,flips]),strict=True))


class ReachSearch(PreviewSearch):
    action=True


class Reach(Preview):
    bank=ReachSearch
