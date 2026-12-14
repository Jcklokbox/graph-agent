# Research snapshot · 2026-12-14

This recovery branch imports the research sources (not the original local
Git history) on top of `e79d3f2b7fa5059840c8089a6fb5a20ace7890f6`.
No default-controller change. For the live decision and limits read
[State](../STATE.md). [Context](../context/README.md) is historical. Revisit, Journey,
Occasion, Context and the Field Panel are research only. T4 has not been
opened. All prior comparisons, including files labelled holdout or blind,
are **spent** synthetic experiments, not new evidence. The test scripts use
simulated hidden variables; there is no closed population here.

- Source snapshot: `4b390e1f1e3eb28e07e9701b27dd5b1b3c93423c`,
  policy lock `4d293727ae5a533877a94197816098a1e089bcf6`. The two
  context archives below have identical source bytes. The larger one
  preserves the original bundle, paid action tapes and study receipts.
  For exact reconstruction, check its digest, unpack into a fresh private
  directory and follow its README. Use `python -B -S CHECK.py --summary`
  there with CPython 3.11. The smaller archive contains the score reports
  without the full tapes. Do not copy entire archives to Git.
- Additional timing lab: `e12399813612a2c331a5d5d68a6b90b19154df92`,
  identical files in field_panel except README, which links this note.
  The lab archive has measurement logs and the original scripts. The
  decision audit includes the separate timing analysis, spent pair
  recount and patch already reflected in docs/AUTONOMY.md.
- Historical Field Panel: `b1ae2f5f9af018b38fc0f4293bcee548d1f8b8ec`.
  Only exposed aggregate scores in Git. For the original release check
  the field-panel archive digest, extract outside this checkout and run
  `python -m field_panel.report --sources` from its graph-agent directory,
  with the supplied frozen-v60 as a sibling. Do not add the raw
  records, private material or historical Git objects to this branch.

## Archive inventory

Owner-held files. Locate by exact filename in the project owner's saved
files and verify with SHA-256 before use. A public checkout suffices
for research on open examples but cannot restore private raw evidence.

```text
652e616c78862a7af5f2bd37e830f33b2923301d57787cb64811e26f23a59d2f  graph-agent-context-evidence.zip
74801e69768514e9ae84977bb11b7eafafa2b38f9b08471cd5f7ab66b82dc7fc  graph-agent-context-source.zip
52e5f3312b65804f929d9f4a5b0df7c02614b34ec4986b12e6d0158288bce272  graph-agent-decision-audit.zip
a7096eb5120265a633c115de8fa1d6c8db35a175d52c0be07a8949216d03a952  graph-agent-field-panel-1-source.zip
315c23caead77b9a9a4262db04717ed220c51e69e5497397cee2cd1999ea8bcb  graph-agent-local-lab-e123998.zip
```
