"""Compare two local source trees, without importing them in the same process.

Run from repository root: python tools/compare_controller.py path/to/prior/checkout
Only deterministic synthetic inputs and previously exposed development prefixes.
No network, no staged runners, no new evidence. No saved outputs are overwritten.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def digest(*values):
    """Hash arrays in a named selection of live state, not object layout or paths."""
    hasher = hashlib.sha256()

    def add(x):
        if isinstance(x, np.ndarray):
            hasher.update(str((x.shape, x.dtype.str)).encode())
            hasher.update(x.tobytes())
        elif isinstance(x, dict):
            for k, v in x.items():
                add(k)
                add(v)
        elif isinstance(x, (tuple, list)):
            for child in x:
                add(child)
        else:
            hasher.update(repr(x).encode())
        hasher.update(b"\0")

    for value in values:
        add(value)
    return hasher.hexdigest()


def checkpoint(agent):
    model = agent.factor
    reward = model.reward

    def select(obj, names):
        return digest(*(getattr(obj, name) for name in names.split()))

    def group_state(group):
        members = [
            select(h, "ntr non ntot b") if hasattr(h, "ntr") else select(h, "hist t") for h in group.hs
        ]
        return digest(group.chans, group.logw, members)

    process = model.proc
    candidates = [tuple(group_state(c[part]) for part in ("merged", "sep1", "sep2")) for c in process.cand]
    return dict(
        process=digest(
            [group_state(g) for g in process.groups],
            candidates,
            process.pair_s,
            process.merges,
            process.discovery.source,
            process.tested_evidence,
        ),
        sensory=select(
            model,
            "q0 q1 ev _E g0 g1 evg mu Sg shared_mu shared_cov rate0 rate1 cue "
            "expert used z mz places background slow hist logw _slot_src _slot_li",
        ),
        motion=select(
            reward,
            "slots base split evidence trans trans_total recent_trans control_mass "
            "known_mode_roles switches _mode_steps _log_change archive_mode",
        ),
        payoff=select(
            reward,
            "type_count type_sum on evidence_type onset onset_reward anchors "
            "ctx_n ctx_s ctx_atoms ctx_amount joint_key joint_count joint_amount "
            "joint_prob joint_edge",
        ),
        replay=digest(list(reward.replay)),
    )


def sample(root):
    source = root.resolve() / "development"
    if not (source / "agents/v60.py").is_file() or not (source / "envs/tasks.py").is_file():
        raise ValueError(f"{root} is not a graph-agent source checkout")
    sys.path.insert(0, str(source))
    if (root / "development/graph_agent").is_dir():
        from graph_agent import Agent
    else:
        from agents.v60 import Agent
    from envs.tasks import SPLITS, VARIANTS

    def trace(name, agent, obs, steps, advance):
        f = agent.factor
        # The old agent exposes only Q. Intercept the *actual* scoring pass;
        # never consume extra random numbers or issue a second prediction.
        if not hasattr(agent, "last_decision"):
            original = f.two_step_values

            def record(*args):
                nonlocal scores
                scores = original(*args)
                return scores

            f.two_step_values = record
        scores = None
        for t in range(steps):
            action = agent.step(obs)
            if hasattr(agent, "last_decision"):
                scores = np.asarray(agent.last_decision.scores)
            prediction = digest(f._memo[1])
            obs = advance(obs, action, t)
            agent.learn(obs)
            row = dict(
                case=name,
                step=t,
                q=[float(x).hex() for x in scores],
                action=action,
                prediction=prediction,
                rng=digest(agent.rng.bit_generator.state, f.rng.bit_generator.state),
            )
            if t in {3, 10, 63, 95, 299, 320, steps - 1}:
                row.update(checkpoint(agent))
            print(json.dumps(row, sort_keys=True))

    def tape(obs, a, t):
        pos = (int(np.argmax(obs[:3])) + a) % 3
        reward = 0.5 if pos == 1 else 0.45 if pos == 2 else float(obs[3] and not obs[4])
        return np.array([pos == 0, pos == 1, pos == 2, (t + 1) % 7 < 2, (t + 1) % 11 < 3, reward])

    for seed in (7, 29):
        trace(f"spec-{seed}", Agent(6, 3, 5, seed), np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.5]), 96, tape)
    for payoffs in ((0.1, 0.9), (0.49, 0.51), (0.51, 0.53)):
        trace(
            f"constant-{payoffs}",
            Agent(6, 2, 5, 1),
            np.array([0.0] * 5 + [0.5]),
            80,
            lambda obs, a, t: np.array([0.0] * 5 + [payoffs[a]]),
        )
    # Exercise the historical optional RNG draws, non-default projection sample
    # size, and a value coordinate in the middle rather than at the end.
    trace(
        "posterior",
        Agent(6, 3, 2, 7, posterior=True, draws=3),
        np.array([1.0, 0.0, 0.5, 0.0, 0.0, 0.0]),
        48,
        lambda obs, a, t: tape(obs[[0, 1, 3, 4, 5, 2]], a, t)[[0, 1, 5, 2, 3, 4]],
    )
    # At t=69 the information option, not the optimistic forecast, selects action zero.
    rewards = np.random.default_rng(19)

    def blinking_cue(obs, a, t):
        reward = float(a == int(obs[2])) if rewards.random() < 0.3 else 0.5
        return np.array([a == 0, a == 1, (t + 1) % 2, 0.0, 0.0, reward])

    trace(
        "information reversal", Agent(6, 2, 5, 0), np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.5]), 70, blinking_cue
    )
    _, _, env_seed, brain_seed = SPLITS["dev"]
    for name, seed, n in [
        ("canc-noise3", 15, 160),
        ("aut-serial300", 6, 380),
        ("dist-delay3", 1905953054, 160),
    ]:
        variant = VARIANTS[name]
        env = variant.make(env_seed + seed)
        trace(
            name,
            Agent(variant.n_inputs, variant.n_actions, 11, brain_seed + seed),
            env.reset(),
            n,
            lambda obs, a, t: env.step(a)[0],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("--sample", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.sample:
        sample(args.previous)
        return

    def collect(root):
        cmd = [sys.executable, __file__, "--sample", str(root)]
        return [json.loads(row) for row in subprocess.check_output(cmd, text=True).splitlines()]

    current = Path(__file__).resolve().parents[1]
    if args.previous.resolve() == current:
        parser.error("Provide a separate previous checkout; comparing a tree to itself proves nothing")
    before = collect(args.previous)
    after = collect(current)
    for old, new in zip(before, after, strict=True):
        if old != new:
            keys = [k for k in old if new.get(k) != old[k]]
            raise SystemExit(f"First difference: {old['case']}, step {old['step']}: {keys}")
    checkpoints = sum("motion" in row for row in before)
    print(
        f"{len(before)} steps match: binary64 Q, actions, predictions and both RNG streams; "
        f"{checkpoints} matching state checkpoints."
    )


if __name__ == "__main__":
    main()
