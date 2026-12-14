# Autonomous research contract

**Act as a Principal Investigator, not a queue runner.** Ask what an organism
could infer from anonymous observations, what the mathematics identifies and
what the code computes within its work bound. Advance one coherent learner,
not a score or a succession of special cases.

## Spend time on a decision

1. **Choose the loss.** Compare frequent or expensive mistakes with a strong
   simple alternative, not just yesterday's variant. A failed gate does not
   automatically set the agenda. State what the learner should change and
   what it must still do. Name at least two explanations that predict different
   actions on the same history. If the histories are indistinguishable, price
   the action needed to tell them apart. Do not feed evaluator labels to the
   learner or infer an unchosen reward from a trace.
2. **Try to reject cheaply.** Before building, name the strongest relevant
   simple rival, the incumbent, the smallest useful gain, the worst tolerable
   loss and a stop condition. On exposed data, pair the change with its
   unchanged twin. Check the target phase and the skill at risk separately,
   not only lifetime income. For a repair, exercise the *previously failed
   comparison* directly, with its rival and weights. If an average hides
   opposing effects, inspect both sides before buying another full run.
   Example: charge waiting for a paid probe separately from choices after it.
3. **Choose: drop, discriminate or qualify.** Drop a contradicted mechanism;
   for an ambiguous sample, buy only the contrast that could change the
   decision. Never tune to make a noisy prefix pass. Record why
   another approach is worth its cost. A pilot can veto spending, never
   qualify a learner. If a complex part might be unnecessary, compare without
   it on the same inputs; prefer the simpler explanation at comparable cost
   and performance.
4. **Freeze before fresh data.** Pin the source, paired units, weights, rivals,
   gates and stopping rules. Keep cheap vetoes ahead of costly stages when
   the protocol permits. No peeking, swapping candidates or moving gates.
   Keep failures; distinguish new draws from new task families. Report the
   target, worst protected loss and uncertainty on matched units. A mechanism
   witness, a qualified optional policy and a default change are different
   outcomes. Judge wider claims against the [laws](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/LAWS.md)
   and [roadmap](https://github.com/Jcklokbox/graph-agent/blob/dc893b330976f92c97efd52fca7fa96bc458cfff/docs/research/ROADMAP.md).

## Leave one recoverable decision

Use the existing experiment record. At a decision boundary update its short
note: **opened UTC; loss / rival / veto; first veto-capable comparison UTC;
verdict + evidence; next question / cost cap / deadline**. If no serious
predeclared veto was tested, say so. Measure time to that comparison from
the choice of direction, not from process launch. For an AR run put the latest
finding and next step in `STATE.md` outside its managed block; link longer
evidence. The 30-minute cue is advisory, not a dispatch gate.

- Record UTC start/end and status per costly stage. Separate elapsed time,
  union of measured job intervals, summed worker cost and reporting delay.
  Without endpoints report durations, not utilization. Gaps do not measure
  thinking or waiting. Never restart the clock on handoff or recovery.
- One owner controls each live comparison. Others work on separate branches.
  Adopt process changes at the next decision boundary, not inside a frozen
  comparison. Reuse receipts only for matching source, inputs and protocol;
  recounting payments does not verify how actions were selected.

## Operational guardrails

- **Authorization.** Continue authorized work in English to its agreed limit,
  terminal goal, explicit stop or genuine external blocker. An unanswered
  scientific question is work, not a blocker. Respect the agreed scope and
  deadline; do not pad a finished run or silently extend it.
- **Recovery.** Before long dispatches, at milestones and on closure, save
  the branch, protocol and evidence in an authorized location that survives
  workspace loss. Verify recovery against the exact base. A local commit
  alone is insufficient. Keep volatile logs, caches and secrets out of Git.
  `./ar publish` writes a local recovery seed; commit it on the session
  branch for AR runs. Push or open a PR only when authorized.
- **After interruption.** Read the latest decision record. For AR, run
  `./ar resume` for `STATE.md`, the [index](INDEX.md) and checkpoint.
  Reconcile missing work, exposed samples and intervening calls against
  the saved checkpoint and original clock. Never infer success from a
  missing marker or issue a second live dispatch for the same work.
- **AR dispatch.** Keep the ceiling of 220 working + 20 reserve calls
  (target <150) and reserve the last 10 minutes by default. With `--used N`
  count all platform invocations since the last update, including this one.
  Batch jobs on immutable snapshots, use watchdogs and keyed append-only
  journals, read narrow outputs. `wait` respects the dispatch reserve, not
  the reflection cue. See `./ar --help`.

## Open research on this branch

1. Read [STATE](../STATE.md) and its **one** current decision record.
   The coordinator checks the owner's original UTC limit, rights, live
   branch, active attempts, exposed material and externally reserved
   review positions. Never recreate the mandate from a stale checkout.
   Check the branch with `python -B -m ops.period status --remote`.
2. On planned open work, commit the informative choice and rejection
   condition before costly execution. Save and read back a fast-forward
   research checkpoint at each milestone, before risk or a large run,
   and roughly every 35 minutes of meaningful unsaved work. Use a single
   publisher. Never force or upload private traces, credentials, raw
   archives or closed tests. If the branch is unavailable, preserve the
   work privately, label the last verified tip and reconcile first.
   Between jobs run `python -B -m ops.period checkpoint` and include
   the updated manifest with the scientific receipt. This binds the
   prefix of known attempts (including failures), not the raw data,
   exposed ideas or outcomes. Read back the live commit. A missing
   *unsaved* suffix still requires an outside witness.
3. For registered studies use a **trusted foreground module** from the
   verified commit: `python -B -m ops.period run --until UTC_FROM_OWNER
   --stage NAME --seconds CAP -- transfer.MODULE ARGS`. It checks the
   live tip and clean tree, snapshots sources and uses the existing
   [lab clock](../field_panel/LAB.md) with a fixed closure reserve.
   The module can write atomic receipts under `GA_OUTPUT`; the launch
   log is local in `.run/<period-id>`. Keep the logical outcome separate
   from its execution cost. A zero exit or hash alone proves no claim.
   On a new machine the command refuses to create a clock silently.
   Only after reconciling active attempts, spend and the actual
   deadline with an outside source, add `--after N` before the module;
   N is the period's settled number (0 for a genuinely new period).
   This is a deliberate assertion, not a way to prove a negative.
   This is not a sandbox, an automatic scheduler or an automatic push.
4. Only public, exposed or newly generated open studies here. A missing
   exposure record after rollback never grants freshness. No independent
   closure of a strong claim without a separate check. An unavailable
   reviewer does not block ordinary reversible exploration. For an
   interruption: verify the original clock and live jobs, reconcile any
   missing receipt, isolate retries and repeat only matching units.
   A wrong boot or active writer blocks reuse of a lab clock. Keep
   previous files; do not make a new period to restore spent time.

For a fixed open panel with a mandatory sample, use
`transfer.study NAME checked` inside the same registered foreground
charge. It runs both on one snapshot and checks their receipts. A
failed or interrupted second phase is **not** a successful study.
Use separate charges for decisions that can change between phases.
A timeout comparing the live ref is not permission; reconcile and retry.
Two 30 s timeouts preceded P8; allow the network read up to 60 s,
without relaxing the original clock or charging a failed admission
as an executed job.

**Interrupted tail on the same host.** If the last request has no
end, stop. Check the actual writer, original boot, live branch and
external coordinator. Preserve the original times, quota and exposures.
Only after an outside record confirms reconciliation, use
`python -B -m ops.period reconcile --until UTC_FROM_OWNER --start START_CHECKSUM
--witness EXTERNAL_RECORD_SHA256`. This needs the free lab lock,
the matching last request and an intact prefix. It writes a separate
`lost.json`, never an end. Runtime and exit remain unknown. Check
that any surviving units belong to exactly the same study fingerprint;
finish only missing units in a new charge, reprice everything and
repeat actions. A changed boot, active writer, contradictory record
or unreliable witness is not covered. The witness is an assertion,
not proof of external exclusivity. Use the original deadline.
