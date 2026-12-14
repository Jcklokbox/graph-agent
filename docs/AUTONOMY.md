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
the choice of direction, not from process launch. The 30-minute cue is advisory, not a dispatch gate.

- Record UTC start/end and status per costly stage. Separate elapsed time,
  union of measured job intervals, summed worker cost and reporting delay.
  Without endpoints report durations, not utilization. Gaps do not measure
  thinking or waiting. Never restart the clock on handoff or recovery.
- One owner controls each live comparison. Others work on separate branches.
  Adopt process changes at the next decision boundary, not inside a frozen
  comparison. Reuse receipts only for matching source, inputs and protocol;
  recounting payments does not verify how actions were selected.

## Open research on this branch

Use the full `research/transfer` history (the default branch is not
this project handoff), [STATE](../STATE.md) and its two live links.
The [older AR rules](https://github.com/Jcklokbox/graph-agent/blob/e80921baa23bb3f6bbfb26b4867af09e88e0af83/docs/AUTONOMY.md)
apply only to those historical runs. Text headed “current” in an
old study does not supersede this contract.

1. **Check authority and state.** The coordinator passes the branch,
   owner-approved scope, UTC limit, publication rights and last live
   witness to the lead, including any reserved review. No default
   change, closed data, visibility change or wider publication. Use
   only open studies. Check `python -B -m ops.period status --remote`
   against that authority. A stale checkout, rollback, inaccessible
   ref or lost record is not evidence for permission or freshness.
   Unknown old exposure counts as spent.
2. **If active**, use the original limit and saved attempt prefix.
   Do not open another period. If expired, settle the old state
   before new work; never recover time by starting another clock.
   If closed, opening needs an actual new external mandate; see
   below. A status print, local clock or credential cannot grant one.
3. **Save the question before spending.** Enter the choice and veto
   in the active record. A single publisher commits code and record
   together and verifies a fast-forward research update against
   the actual remote branch. Verify before risk, after each milestone,
   about every 35 minutes of meaningful unsaved work, on pressure
   and at closure. If the network fails, save privately and label
   the last verified tip. Reconcile before retrying. No force, secrets,
   personal notes, closed material or raw archives in Git.
4. **Run** a trusted foreground module in the verified clean checkout.
   Use the actual UTC string from outside, not a fresh timeout.
   Replace the capitalized arguments below. For a necessary sample
   use one snapshot and one admission. Only after checking there is
   no other attempt, with a new or lost machine clock, add
   `--after N` before `--`. N is the reconciled attempt number,
   zero only at the beginning. The assertion is not proof.

```sh
python -B -m ops.period run --until UTC --stage LABEL --seconds CAP -- transfer.study NAME checked
python -B -m ops.period checkpoint --study NAME
```

5. **Collect before editing sources.** The second command binds the
   local attempt prefix and, for a single fresh checked study just
   completed, verifies both phases and copies the matching summary
   and cost into `transfer/results`. Always review the scientific
   interpretation separately. For a retry, a nonstandard stage or
   multiple revisions use `checkpoint` without `--study` and account
   for each attempt explicitly. Missing or conflicting outputs never
   count as success. Archive large evidence privately with a locator,
   digest and recovery path. Include the manifest with the record and
   receipts. Read back the new full SHA. At closure resolve outstanding
   reviews, identify losses and next question, set `state` to `closed`,
   save and verify again. The launch path signals unsaved attempts;
   it cannot push, schedule, police direct commands or certify review.
6. **After loss**, check the remote head, original clock and exposed
   or still-running work against an external witness. Inspect
   `.run/<id>`, the [lab clock](../field_panel/LAB.md), its boot and
   active writers. Do not issue a duplicate or reuse an uncertain
   folder. If the whole machine is gone, recover the last sealed
   prefix on a clean machine only after reconciliation, not with a
   new period. An entirely missing unsealed tail cannot be detected
   locally. Do not infer savings, clean execution or fresh data.
   A live-ref timeout (even 60 s) means admission is unknown, not
   that the remote failed to save.

## Next period, only after fresh approval

```sh
python -B -m ops.renew --id ID --start UTC --until UTC --reserve SECONDS --missed "REASON"
```

Preview first. Use a new identifier and actual start and end UTC
timestamps ending in Z, normally 1,800 seconds for closure. If an
external reader can be scheduled, **replace** the missed option
with `--review FROM TO SHA256` as below. With a clean, checked
closed predecessor, add `--write` to prepare only the local manifest.
Write one decision under `## Opening ID` in the active record,
including the loss, competitor, veto and exposure. Register both as
the first verified commit on the closed anchor. Launch only after
the read-back; an uncommitted opening will not run. Keep prior
results in history, not duplicative current checklists.

### Outside review, if available

For the next independent trials only: one secret, uniformly drawn
second in the preregistered UTC interval [FROM, TO). Before FROM, the
coordinator or reader draws `offset=secrets.randbelow(duration_seconds)`
and `nonce=secrets.token_hex(16)`. Commit only the lowercase SHA-256
hex digest of these ASCII bytes, with substituted values and no LF:
`ga-review-v2/ID/FROM/TO/offset/nonce`. Keep the original and wake
outside the lead's checkout. A file cannot wake the reader.

The reader initiates at that instant. Take the first real decision
boundary at or after it and before TO, even a deferral. If work spans
the signal, inspect the already frozen material in parallel. No
substitute case, no waiting on reversible work. Seal initial intent
externally; send primary evidence, not the lead's preferred answer.
Ask for a competing prediction, veto and cheap discriminator.

On response reveal the draw. Record `offset` (integer), `nonce` (hex
string), `ready`, `answered`, `next_spend` (UTC times), `complete`
(boolean), and `status` in that ticket. Write one matching heading
`### Review ID · STATUS` with evidence, access cost, waiting, original
decision and impact. Use early only for complete replies within
720 s of readiness and before the next material charge. Otherwise
use incomplete, over-budget or late respectively. Use unspent only
at closure if there was no next charge; omit its time. For a miss
write missed and a reason, not a replacement draw. The checks test
consistency, not actual access, originality or timely delivery.

At the next closure ask whether the protection changed a decision
or found a consequential gap at acceptable cost. Retain or remove
the optional review explicitly; do not multiply roles. Repeated
misses restrict expensive claims, not ordinary inquiry. No major
qualification without a separate check. [Trial evidence](../ops/TRIAL.md).

**Interrupted tail on the same host.** Settlement is permitted
during the closure reserve, not at or past the original deadline. A
new run is not permitted during that reserve. If the last request has no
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
