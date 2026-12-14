"""What else was true the last time some bit took a particular value?

No named cue, beacon, start signal, privileged lag or episode reset.
The candidate questions and the memory budget are supplied; their
predictive value is learned separately at each current scene.
"""

from dataclasses import dataclass

from research.origin_agent import OriginAgent, OriginForecast
from research.revision_agent import Plain, Starts


class Registers:
    """At most two immutable frames per sensor, not a growing episode log."""

    def __init__(self, sensors):
        self.frames = {}
        self.questions = tuple(
            (i, v, j) for i in range(sensors) for v in (0, 1) for j in range(sensors) if j != i
        )

    def observe(self, x):
        for i, bit in enumerate(x):
            self.frames[i, bit] = x

    def read(self, source=None):
        # A hypothetical step to the next place would have just left
        # source. At the current place, source is already the last entry.
        values = []
        for i, v, j in self.questions:
            frame = source if source is not None and source[i] == v else self.frames.get((i, v))
            values.append(None if frame is None else frame[j])
        return tuple(values)


@dataclass(frozen=True, slots=True)
class EventForecast:
    path: OriginForecast
    plain: Plain
    questions: tuple[tuple[int, int, int], ...]
    readings: tuple[int | None, ...]
    weights: tuple[float, ...]
    tables: tuple[tuple[float, ...], ...]
    selected: int | None
    context: tuple[tuple[float, ...], ...] = ()

    def pair(self, k):
        v = self.readings[k]
        return (0.5, 0.5) if v is None else self.tables[k][2 * v : 2 * v + 2]

    @property
    def mean(self):
        path, plain = self.weights[:2]
        left, right = (plain * p for p in self.plain.rates)
        for k, weight in enumerate(self.weights[2:]):
            a, b = self.pair(k)
            left += weight * a
            right += weight * b
        return tuple(path * p + base for p, base in zip(self.path.mean, (left, right) * 2))

    @property
    def rates(self):
        if self.selected is None:
            return self.mean
        if self.selected == 0:
            return self.path.rates
        if self.selected == 1:
            return self.plain.rates * 2
        return self.pair(self.selected - 2) * 2

    def describe(self, k):
        i, v, j = self.questions[k]
        rates = tuple(round(p, 3) for p in self.pair(k))
        rule = f"when bit {i} was last {v}, bit {j} was {self.readings[k]}: {rates} (mass {self.weights[k + 2]:.3f})"
        if not self.context:
            return rule
        keep, *drops = self.context[k]
        return f"{rule}; exact frame {keep:.3f}, omit bit 0..{len(drops) - 1}: {tuple(round(p, 3) for p in drops)}"

    def explain(self):
        best = max(range(len(self.questions)), key=lambda k: self.weights[k + 2])
        if self.selected is None:
            mode = "mean"
        elif self.selected == 0:
            mode = "drew path: " + self.path.explain()
        elif self.selected == 1:
            mode = "drew ordinary rates"
        else:
            mode = "drew " + self.describe(self.selected - 2)
        return (
            f"{mode}; path {self.weights[0]:.3f}, ordinary {self.weights[1]:.3f} ({self.plain.explain()}); "
            f"leading event: {self.describe(best)}"
        )


class Counts:
    """One history per current context, one pair of actions per reading."""

    def __init__(self, n):
        self.counts = [[(0.0, 0.0)] * 4 for _ in range(n)]
        self.tables = ((0.5,) * 4,) * n

    def observe(self, values, action, won):
        # Simple control from the reversal comparison: retain 95% of
        # evidence per visit to this scene. Zero is not a missing reading.
        updated = []
        for v, cells in zip(values, self.counts):
            index = None if v is None else 2 * v + action
            for j, (wins, tries) in enumerate(cells):
                cells[j] = 0.95 * wins + (index == j) * won, 0.95 * tries + (index == j)
            updated.append(tuple((w + 0.5) / (n + 1) for w, n in cells))
        self.tables = tuple(updated)


class Questions:
    """One predictive comparison, not separate policies voting on actions."""

    def __init__(self, questions, renewal, pools=(), *, memory=Starts, table=Counts):
        self.questions = questions
        n = len(questions)
        self.ordinary = memory(renewal)
        self.weights = self.prior = (0.5, 0.25) + (0.25 / n,) * n
        self.stores = (table(n), *pools)
        self.context = ()
        if pools:
            self.base = (0.5,) + (0.5 / len(pools),) * len(pools)
            self.context = (self.base,) * n
        self.refresh()

    def forecast(self, path, values, rng):
        selected = None
        if rng is not None:
            u = rng.random()
            for selected, w in enumerate(self.weights):
                u -= w
                if u < 0:
                    break
        return EventForecast(
            path,
            self.ordinary.view,
            self.questions,
            values,
            self.weights,
            self.tables,
            selected,
            self.context,
        )

    def observe(self, values, action, won, path_likelihood, hazard):
        # Score the actual choice under every explanation before updating any counts.
        rates = [self.ordinary.view.rates[action]]
        for v, table in zip(values, self.tables):
            rates.append(0.5 if v is None else table[2 * v + action])
        likelihood = (path_likelihood, *(p if won else 1 - p for p in rates))
        masses = [w * p for w, p in zip(self.weights, likelihood)]
        z = sum(masses)
        self.weights = tuple((1 - hazard) * m / z + hazard * b for m, b in zip(masses, self.prior))
        self.ordinary.observe(action, won)
        if self.context:
            self._compare(values, action, won, hazard)
        for store in self.stores:
            store.observe(values, action, won)
        self.refresh()

    def _compare(self, values, action, won, hazard):
        # The context weights are conditional on the corresponding event.
        updated = []
        for k, (v, weights) in enumerate(zip(values, self.context)):
            if v is None:
                updated.append(weights)
                continue
            index = 2 * v + action
            rates = (store.tables[k][index] for store in self.stores)
            masses = [w * (p if won else 1 - p) for w, p in zip(weights, rates)]
            z = sum(masses)
            updated.append(tuple((1 - hazard) * m / z + hazard * b for m, b in zip(masses, self.base)))
        self.context = tuple(updated)

    def refresh(self):
        if not self.context:
            self.tables = self.stores[0].tables
            return
        mixed = []
        for k, weights in enumerate(self.context):
            rows = [store.tables[k] for store in self.stores]
            mixed.append(tuple(sum(w * p for w, p in zip(weights, col)) for col in zip(*rows)))
        self.tables = tuple(mixed)


class EventAgent(OriginAgent):
    """Read registers without changing them. Write only after a real choice."""

    registers = Registers
    memory_type = Starts
    table_type = Counts

    def __init__(self, sensors, seed=0, *, renewal=0.005, share=False, **kwargs):
        super().__init__(sensors, seed, pairs=True, **kwargs)
        self.book = self.registers(sensors)
        self.places = {}
        self.pools = {} if share else None
        self.renewal = renewal
        self.empty = Questions(self.book.questions, renewal, memory=self.memory_type, table=self.table_type)

    def _questions(self, x, *, learn=False):
        if x in self.places:
            return self.places[x]
        if self.pools is None and not learn:
            return self.empty
        pools = []
        if self.pools is not None:
            # Dropping one unknown bit ties exactly two binary frames.
            # A hypothetical read may borrow data but must never insert a row.
            for i in range(len(x)):
                key = i, x[:i] + x[i + 1 :]
                table = self.pools.get(key)
                if table is None:
                    table = self.table_type(len(self.book.questions))
                    if learn:
                        self.pools[key] = table
                pools.append(table)
        terms = Questions(
            self.book.questions, self.renewal, pools, memory=self.memory_type, table=self.table_type
        )
        if learn:
            self.places[x] = terms
        return terms

    def _forecast(self, x, predecessor, rng=None, *, source=None):
        path = super()._forecast(x, predecessor, rng, source=source)
        terms = self._questions(x)
        return terms.forecast(path, self.book.read(source), rng)

    def _outcome(self, origin, predecessor, signal, action, won):
        q = super()._outcome(origin, predecessor, signal, action, won)
        terms = self._questions(origin, learn=True)
        terms.observe(self.book.read(), action, won, q, self.hazard)
        if self.pools is not None:
            # Update predictions at the other ends of changed contexts.
            # Their local weights, visits, and exact counts do not change.
            for i, bit in enumerate(origin):
                other = origin[:i] + (1 - bit,) + origin[i + 1 :]
                if other in self.places:
                    self.places[other].refresh()
        self.book.observe(origin)
