"""Replace estimated magnitudes by two fixed ranks before projecting supply."""
from dataclasses import replace
from math import copysign

from transfer.quotes import Aligned,Clerk


class Ordered(Aligned):
    def fit(self):
        links=super().fit()
        if len(links)!=2 or not all(x.price for x in links):
            return links
        # Only the order and sign of the two prices matter. The ratio
        # 4:5 makes gaining access to an otherwise unavailable offer
        # worth more than a reversal on a disagreement.
        def ordered(i,x):
            a,b=abs(x.price),abs(links[1-i].price)
            return replace(x,price=copysign(.25 if a>b else .20 if a<b else .225,x.price))
        return tuple(ordered(i,r) for i,r in enumerate(links))


class Ranked(Clerk):
    bank=Ordered
