"""Change the prediction problem, not the payoff rule or schedule.

Display the advance cue multiplied by k. One step later the matching
port still shows the true cue. It is now a deterministic parity of two
anonymous inputs, not a relayed wire. On cue-only edits a single raw
bit changes; the entire factorial still spans every raw combination.
"""
from transfer.switchboard import Switchboard,PLAN as PREVIOUS
from transfer.visible import Preview,PreviewSearch


PLAN=dict(PREVIOUS,namespace="opportunity:open:coded-1",domain="encoded")


class Encoded(Switchboard):
    def display(self,state,row,u,c,pay):
        return super().display(state,row,u,c*row[3],pay)


class DirectSearch(PreviewSearch):
    unary=True


class Wire(Preview):
    bank=DirectSearch
