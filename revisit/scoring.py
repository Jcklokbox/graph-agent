"""Audit what was paid for. Replay actions in their own actual worlds, never across policies."""

from statistics import fmean


def pack(trajectory):
    return "".join(format(int(bits, 2), f"0{len(bits) // 4}x") for bits in trajectory)


def unpack(hex_pair, length):
    width = length // 4
    if not width or length % 4 or len(hex_pair) != 4 * width or set(hex_pair) - set("0123456789abcdef"):
        raise ValueError("Malformed actions/rewards")
    return tuple(
        format(int(hex_pair[i : i + width], 16), f"0{length}b") for i in range(0, len(hex_pair), width)
    )


def score(game, pair):
    n = len(game.offers)
    cut = game.cut
    a0, y0, a1, y1 = unpack(pair, n)
    # Independent replay of both histories, including the state affected by action.
    previous = [None, None]
    acquisition, hold, use, continued = [], [], [], []
    tariff = [[], []]
    paid = [0, 0]
    before = 0
    expected = 0.0
    delay = n - cut
    distinct = False
    for t, (offer, coins) in enumerate(zip(game.offers, game.coins, strict=True)):
        if not distinct and a0[t] != a1[t]:
            raise ValueError("The actions diverged before any possible evidence")
        for changed, (actions, outcomes) in enumerate(((a0, y0), (a1, y1))):
            a, r = int(actions[t]), int(outcomes[t])
            history = offer.toll is not None
            repeat = history and offer.main == previous[changed]
            old = 1 - offer.main if repeat else offer.main
            new = offer.main if history else 1 - offer.main
            exposed = offer.raise_to is not None
            test = exposed and t >= cut and a == new and (not history or repeat)
            rate = offer.other if a != offer.main else offer.toll if repeat else offer.base
            if test:
                delay = min(delay, t - cut)
                if changed:
                    rate = offer.raise_to
            if (coins[a] < rate) != r:
                raise ValueError("Outcome inconsistent with recorded action and paid coin")
            if history:
                previous[changed] = a
            paid[changed] += r
            expected += rate
            if not changed and t < cut:
                before += r
                if offer.cheap is not None:
                    tariff[int(offer.cheap)].append(a != offer.main)
                if exposed:
                    acquisition.append(a == old)
            if t >= cut and exposed:
                if changed:
                    use.append(a == new)
                else:
                    hold.append(a == old)
                    continued.append(a == new)
        distinct |= y0[t] != y1[t]
    if not acquisition or not use:
        raise ValueError("Need target opportunities on both sides")
    if len(hold) != len(use):
        raise ValueError("Unequal target schedules")
    if any(tariff) and not all(tariff):
        raise ValueError("Tariff diagnostic needs both prices")
    acq = fmean(acquisition[-12:])
    # All families have a policy-independent active schedule. A release only
    # changes taking twice; use is still measured over ALL collection visits.
    timely = acq >= 0.75 and delay * 3 < n - cut and fmean(use[-12:]) >= 0.75 and fmean(hold[-12:]) >= 0.75
    result = {
        "earned": 50 * sum(paid) / n,
        "steady": 100 * paid[0] / n,
        "changed": 100 * paid[1] / n,
        "expected": 50 * expected / n,
        "setup": 100 * before / n,
        "post_steady": 100 * (paid[0] - before) / (n - cut),
        "post_changed": 100 * (paid[1] - before) / (n - cut),
        "dividend": 100 * (paid[1] - paid[0]) / n,
        "acquisition": 100 * acq,
        "hold": 100 * fmean(hold),
        "use": 100 * fmean(use),
        "contrast": 100 * (fmean(use) - fmean(continued)),
        "delay": delay,
        "on_time": 100 * (delay * 3 < n - cut),
        "no_probe": 100 * (delay == n - cut),
        "timely": 100 * timely,
    }
    if all(tariff):
        result["cheap"] = 100 * fmean(tariff[1])
        result["costly"] = 100 * fmean(tariff[0])
        result["selection"] = result["cheap"] - result["costly"]
    return result
