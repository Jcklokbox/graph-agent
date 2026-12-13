# Research state

This is a recovery record for authorized experiments. For normal use,
start with the [controller](README.md), not the experiment history.
Do not start a new run without authorization. For recovery: `./ar resume`
and the [operations index](docs/INDEX.md).

<!-- managed-next -->
- **Run AR-7 (closed):** AR-7 PASS: v60 accepts 3b-2 on the fresh 300-pair gate plus exact parity, isolation and scaling. T4 not opened.
<!-- managed-next -->

- **Historical acceptances:** D65 (3b-1, tree `6f619568dc90`) and v60
  (3b-2, commit `d2c4031`). [Verdicts, exact revisions and limits](docs/EVIDENCE.md).
- **Live controller:** `graph_agent.Agent` targets the behavior of `dc893b3`,
  not the earlier freeze. That baseline already includes [the unchanged-context
  action split](docs/ALGORITHM.md#7-action-values) and shared forecast kernels.
  No new qualification is claimed.
- **Open issues:** serial reversals and delayed distal combinations remain
  stress cases. Thresholded action evidence can miss same-bin differences.
  Experimental reward partitions and intervention budgets remain offline;
  the latter bound overrides, not opportunity costs. Blind T4 remains unopened.
