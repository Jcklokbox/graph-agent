"""Paired, policy-independent schedules. Nothing here is an agent observation except the frame."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random


# Different lengths, price prevalences, persistence, attention gaps and switch dates.
# The separate rehearsal population is the only one for developing this evaluator.
@dataclass(frozen=True)
class Season:
    length: int
    cut_tenths: tuple[int, int]
    run: int
    cheap: int  # out of eight
    gap: int
    common_coin: bool


REHEARSAL = Season(144, (3, 5), 1, 4, 1, False)
SETS = {
    "reed": Season(160, (3, 6), 1, 3, 1, True),
    "stone": Season(224, (3, 7), 2, 4, 2, False),
    "tide": Season(256, (4, 7), 4, 2, 3, False),
}
N = 64
TASKS = ("plain", "flicker", "bit", "pair", "tariff", "local", "echo", "return", "market")


@dataclass(frozen=True, slots=True)
class Offer:
    frame: tuple[int, ...]
    main: int = 0
    base: float = 0.5
    other: float = 0.5
    raise_to: float | None = None  # non-None at all target slots, even before cutoff
    toll: float | None = None  # taking after taking pays this instead
    cheap: bool | None = None

    def rates(self, previous, upgraded):
        """Conditional rates for this history, never sent to or sampled by the actor."""
        main, other = self.base, self.other
        if self.toll is not None and previous == self.main:
            main = self.toll
        if upgraded and self.raise_to is not None:
            if self.toll is None:
                other = self.raise_to
            elif previous == self.main:
                main = self.raise_to
        return (main, other) if self.main == 0 else (other, main)

    def habit(self, previous):
        return 1 - previous if self.toll is not None and previous is not None else self.main


@dataclass(frozen=True, slots=True)
class Tape:
    identity: int  # actor RNG only; shared by the twins
    cut: int
    offers: tuple[Offer, ...]
    coins: tuple[tuple[float, float], ...]


def tape(cohort, number, family):
    if family not in TASKS or not 0 <= number < N:
        raise ValueError((number, family))
    season = REHEARSAL if cohort == "practice" else SETS[cohort]

    def stream(name):
        tag = f"revisit-1|{cohort}|{number}|{family}|{name}".encode()
        return Random(int.from_bytes(sha256(tag).digest(), "big"))

    # Independent random encodings, frequencies, outcomes and cutoff. No change marker.
    code, values, schedule = stream("names"), stream("rates"), stream("schedule")
    order, mask = code.sample(range(3), 3), code.choices((0, 1), k=3)
    incumbent, target = code.randrange(2), code.randrange(2)
    secondary = code.randrange(2)

    def frame(*bits):
        return tuple(v ^ bits[j] for v, j in zip(mask, order, strict=True))

    p = values.uniform(0.49, 0.77)
    q = values.uniform(0.10, p - 0.10)
    r = values.uniform(p + 0.09, 0.985)
    if family in ("tariff", "local"):
        p = values.uniform(0.70, 0.80)
        cheap_rate = values.uniform(0.40, 0.55)
        q = values.uniform(0.10, cheap_rate - 0.10)
        r = values.uniform(p + 0.09, 0.985)
    if family == "return":
        p = values.uniform(0.84, 0.98)
        q = values.uniform(0.18, 0.31)
        toll = values.uniform(0.26, min(0.49, (p + q) / 2 - 0.08))

    # Blocks contain both kinds of signal. In later populations they come in runs;
    # neither block edges nor changes in the display announce the private cutoff.
    frequency = season.cheap if family in ("tariff", "local") else 4
    signals = []
    offers = []
    while len(offers) < season.length:
        if not signals:
            batch = [int(j < frequency) for j in range(8)]
            schedule.shuffle(batch)
            signals = [v for v in batch for _ in range(season.run)]
        bit = signals.pop()
        b, c = schedule.choices((0, 1), k=2)
        here = frame(0, 0, 0)
        if family in ("plain", "flicker"):
            if family == "flicker":
                here = frame(bit, b, c)
            offers.append(Offer(here, incumbent, p, q, r))
        elif family in ("bit", "pair"):
            here = frame(bit if family == "bit" else bit ^ b, b, c)
            offers.append(Offer(here, incumbent ^ bit, p, q, r if bit == target else None))
        elif family in ("tariff", "local"):
            here = frame(bit, b, c)
            active = family == "tariff" or bit == target
            offers.append(
                Offer(here, incumbent, cheap_rate if bit else p, q, r if active else None, cheap=bool(bit))
            )
        elif family == "return":
            if schedule.randrange(3) == 0:
                offers.append(Offer(frame(1, 0, 1)))
            offers.append(Offer(here, incumbent, p, q, p, toll))
        elif family in ("echo", "market"):
            if family == "market":
                offers.append(Offer(here, incumbent, p, q, r))
            offers.append(Offer(frame(1, 0, bit)))
            for _ in range(schedule.randrange(season.gap + 1)):
                offers.append(Offer(frame(0, 1, 1)))
            # The last visit with first bit set contains the relevant remembered bit.
            if family == "echo":
                offers.append(Offer(frame(1, 1, 0), incumbent ^ bit, p, q, r))
            else:
                offers.append(Offer(frame(1, 1, 0), secondary ^ bit, 0.83, 0.17))
        else:
            raise ValueError(family)

    cut = stream("cut").randint(*(j * season.length // 10 for j in season.cut_tenths))
    outcomes = stream("potential payoffs")
    coins = []
    for _ in range(season.length):
        u = outcomes.random()
        coins.append((u, u if season.common_coin else outcomes.random()))
    return Tape(stream("actor").getrandbits(32), cut, tuple(offers[: season.length]), tuple(coins))


def play(game, build, changed, *, observe=None):
    """Two-way actor boundary: no rollouts, free probes, retries or reset at the cut."""
    who = build(game.identity)
    actions = []
    rewards = []
    previous = None
    x = (*game.offers[0].frame, 0.5)
    for t, offer in enumerate(game.offers):
        a = who.step(x)
        if a not in (0, 1):
            raise ValueError("An action must be 0 or 1")
        a = int(a)
        if observe is not None:
            observe(t, who, a)
        p = offer.rates(previous, changed and t >= game.cut)[a]
        r = int(game.coins[t][a] < p)
        if offer.toll is not None:
            previous = a
        actions.append(str(a))
        rewards.append(str(r))
        y = game.offers[t + 1].frame if t + 1 < len(game.offers) else offer.frame
        x = (*y, r)
        who.learn(x)
    return "".join(actions), "".join(rewards)
