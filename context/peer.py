"""Directional information exchange after a paid predictive split."""

from dataclasses import replace

from context.agent import ContextAgent


class Peer(ContextAgent):
    """What earned a check elsewhere can be tested here; it cannot be booked here.

    For choosing a check, an old observation may still apply, may be
    missing, or may now resemble the current forecast on the opposite
    side. Use the best of these possibilities on the stale fraction.
    Unlike the pooled action row, the peer never contains this row's
    earlier direct payments. No observation is double-counted as a new
    target label. The offer is optimistic, not an expected payoff.

    With exchange=False, suppress the cross-check warrant as well as this
    transfer. The conditional location detector remains exactly the same.
    """

    def __init__(
        self, n_inputs, n_actions, value_index, seed=0, *, price=0.04, retention=0.95, exchange=True
    ):
        super().__init__(
            n_inputs,
            n_actions,
            value_index,
            seed,
            price=price,
            retention=retention,
            scale=True,
            borrowing=exchange,
        )

    def _conditional(self, account):
        m = super()._conditional(account)
        if m is None:
            return None
        row, peer, _ = account.bills[m.slot].rows(m.mark, m.present)
        amount = tuple(
            (1 - row.survival[j]) * (max(0.5, row.estimate(j), peer.rate(j) if self.borrowing else 0.5) - 0.5)
            for j in range(self.n)
        )
        return replace(m, fallback=amount)
