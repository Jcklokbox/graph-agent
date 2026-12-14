"""A sampled local return model inside the existing unlabelled event learner."""

from dataclasses import dataclass

from research.effects import Effects, Plan
from research.event_agent import EventAgent
from research.response_agent import ResponseOffer
from research.season_agent import Seasons


@dataclass(frozen=True, slots=True)
class EffectOffer(ResponseOffer):
    plan: Plan | None
    weight: float
    difference: float

    @property
    def base(self):
        return super(EffectOffer, self).scores

    def adjusted(self, scores):
        shift = self.difference / 2
        return scores[0] - shift, scores[1] + shift

    @property
    def scores(self):
        return self.adjusted(self.base)

    @property
    def mean_scores(self):
        return self.adjusted(super(EffectOffer, self).mean_scores)

    def explain(self, action):
        lines = [super(EffectOffer, self).explain(action)]
        if self.plan is None:
            lines.append("Conditional mean of the other explanations. No local continuation.")
        else:
            lines.append(f"Local forms {self.plan.forms}; before carry {self.base}")
            for r in self.plan.rows:
                lines.append(
                    f"  gap bin {r.absence}, n={r.count}, after 0 {r.after_zero}, after 1 {r.after_one}"
                )
            lines.append(
                f"Returning after 1 vs 0: {self.plan.difference:+.5f}, "
                f"weight {self.weight:.3f}, applied {self.difference:+.5f}"
            )
        return "\n".join(lines)


class EffectAgent(EventAgent):
    """Compare what is available now AND what the choice leaves behind.

    Same path, response and cue memories. Replace the ordinary model
    and its repeat credit, not the environment or the feedback loop.
    """

    table_type = Seasons
    anticipate_return = True

    def __init__(self, sensors, seed=0, **kwargs):
        super().__init__(sensors, seed, share=True, renewal=0.02, **kwargs)

    def memory_type(self, renewal):
        return Effects(self.motion)

    def local_evidence(self, frame):
        """Read the real observations underlying the local hypothesis."""
        place = self.places.get(tuple(frame))
        if place is None:
            return "No visits"
        return place.ordinary.evidence()

    def continuation(self, plan):
        return plan.difference

    def offer(self, origin, rng=None):
        predecessor, signal = self.previous or (None, None)
        current = self._forecast(origin, predecessor, source=self.source)
        now = current.mean[2 * signal : 2 * signal + 2] if signal is not None else (0.5, 0.5)
        model = self.places.get(origin, self.empty).ordinary
        w = current.weights[1]
        # Draw one local explanation, or keep the conditional mean of
        # everything else. The same draw also prices the next local return.
        if rng is None or signal is None:
            plan, weight = model.plan(), w
        elif rng.random() < w:
            plan, weight = model.plan(rng), 1.0
            now = plan.rates
        else:
            plan, weight = None, 0.0
            now = tuple((p - w * q) / (1 - w) for p, q in zip(now, current.plain.rates))
        options = tuple(self._option(origin, a, now[a], rng) for a in range(2))
        d = weight * self.continuation(plan) if plan and self.anticipate_return else 0.0
        return EffectOffer(
            origin,
            self.previous,
            options,
            weight == 1.0,
            True,
            current,
            self.anchor and rng is not None,
            plan,
            weight,
            d,
        )
