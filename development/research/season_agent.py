"""An event can remain worth remembering while its meaning changes.

Keep two plausible ages of each four-entry conditional table. A surprise
at one entry can weaken old evidence at its other entries, but does not
tell us which action now pays or whether the rule has reversed.
"""

from dataclasses import dataclass

from research.return_agent import ReturnAgent


@dataclass(frozen=True, slots=True)
class Period:
    mass: float = 1.0
    tries: tuple[int, ...] = (0, 0, 0, 0)
    wins: tuple[int, ...] = (0, 0, 0, 0)
    rates: tuple[float, ...] = (0.5, 0.5, 0.5, 0.5)

    def likelihood(self, index, won):
        p = self.rates[index]
        return p if won else 1 - p

    def add(self, mass, index, won):
        tries, wins, rates = list(self.tries), list(self.wins), list(self.rates)
        tries[index] += 1
        wins[index] += won
        rates[index] = (wins[index] + 0.5) / (tries[index] + 1)
        return Period(mass, tuple(tries), tuple(wins), tuple(rates))


FRESH = Period()


class Seasons:
    """One bounded run-length comparison per question and sharing context."""

    def __init__(self, n, *, renewal=0.02, limit=2):
        if not 0 <= renewal <= 1 or (limit is not None and (not isinstance(limit, int) or limit < 1)):
            raise ValueError("Require a probability and a positive period limit or None")
        self.renewal, self.limit = renewal, limit
        self.periods = [()] * n
        self.tables = (FRESH.rates,) * n

    def update(self, periods, index, won):
        h = self.renewal
        if not periods or h == 1:
            return (FRESH.add(1.0, index, won),)
        options = [(r.mass * (1 - h) * r.likelihood(index, won), r) for r in periods]
        if h:
            options.append((h * 0.5, FRESH))
        # Compare likelihoods before counting this observation. Discarding
        # low-mass histories is the only truncation, not an alarm threshold.
        options.sort(key=lambda t: -t[0])
        kept = options[: self.limit]
        z = sum(p for p, r in kept)
        return tuple(r.add(p / z, index, won) for p, r in kept)

    def observe(self, values, action, won):
        h = self.renewal
        tables = list(self.tables)
        for k, v in enumerate(values):
            if v is None:
                continue
            rows = self.update(self.periods[k], 2 * v + action, won)
            self.periods[k] = rows
            next_rates = [h * 0.5] * 4
            for r in rows:
                retained = (1 - h) * r.mass
                for j, q in enumerate(r.rates):
                    next_rates[j] += retained * q
            tables[k] = tuple(next_rates)
        self.tables = tuple(tables)


class SeasonAgent(ReturnAgent):
    """Same trial pricing and planner. Replace only the event rate tables."""

    table_type = Seasons
