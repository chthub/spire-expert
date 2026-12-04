# Numeric results and provenance

This directory publishes numeric evaluation tables and aggregated outcomes, not run trajectories, training examples or weights. The machine-readable entry point is [`results/index.json`](../results/index.json).

| Result file | Source | Full-run sample | Date |
| --- | --- | --- | --- |
| `unified_v1.json` | Archived round-1 report, source SHA and cell coordinates | Original report: 300; extended paired rows are explicitly labeled | Not recorded in archived source |
| `unified_v2.json` | Archived round-2 report and paired extension | 600 paired games; 200 per Ascension | Not recorded in archived source |
| `unified_v25.json` | Archived unfiltered-data control report and paired extension | 600 paired games; 200 per Ascension | Not recorded in archived source |
| `unified_v3.json` | Final round-3 numeric export and final report, both SHA-pinned | 600 paired games; 200 per Ascension; 40 per character × Ascension | 2026-12-04 (final delivery) |
| `gpt_a10_50.json` | Earlier same-seed comparison report, source SHA and cell coordinates | 50 Ascension-10 games per arm | Not recorded in archived source |
| `gpt_400.json` | Completed sweep CSV, source SHA and row numbers; cached comparison JSON separately SHA-pinned | 400 games: eight groups of 50; cached references use the same 50 seeds per Ascension | 2026-12-03 (sweep completed; reference assembly date) |

Round 3 finished at **473/600** full-run wins: A0 **186/200**, A5 **186/200**, A10 **101/200**. Its final general-ability score is **741/853**. Earlier intermediate exports must not replace these final values.

Each table has an `evaluation` entry. Quiz and single-fight tables have their own denominators in the cells; the full-run sample above does not apply to them. Null dates explicitly mean the archived source did not record the evaluation date. Cached-reference assembly dates do not establish when the underlying reference runs occurred.

Run `python -m release_tools.check_report_numbers --output local/report-number-check.json` to extract ratios and percentages from README and REPORT and find exact normalized numeric candidates in `results/`. The command returns 1 for unmatched values. A candidate with the same number is not proof of semantic agreement: verify model, setting, cohort and denominator against its JSON pointer. In particular, HP examples are not evaluation ratios. The release review records unmatched values and semantic exceptions privately for the prose owner.
