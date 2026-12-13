# Numeric results and provenance

This directory publishes numeric evaluation tables and aggregated outcomes, not run trajectories, training examples or weights. The machine-readable entry point is [`results/index.json`](../results/index.json).

| Result file | Source | Full-run sample | Date |
| --- | --- | --- | --- |
| `unified_v1.json` | Archived round-1 report, source SHA and cell coordinates | Original report: 300; extended paired rows are explicitly labeled | Not recorded in archived source |
| `unified_v2.json` | Archived round-2 report and paired extension | 600 paired games; 200 per Ascension | Not recorded in archived source |
| `unified_v25.json` | Archived unfiltered-data control report and paired extension | 600 paired games; 200 per Ascension | Not recorded in archived source |
| `unified_v3.json` | Final round-3 numeric export and final report, both SHA-pinned | 600 paired games; 200 per Ascension; 40 per character × Ascension | 2026-12-04 (final delivery) |
| `unified_v4.json` | Round-4 report and diagnosis tables, with source SHA and cell coordinates | Checkpoints at step 100 (selected) and step 5,150 (last): 600 full runs each, 2,500 first-act runs each | Not recorded |
| `unified_v5.json` | Round-5 report tables, with source SHA and cell coordinates | Checkpoints at step 2,000 (selected) and step 5,162 (last): 600 full runs each, 2,500 first-act runs each | 2026-12-07 (report completed) |
| `late_evaluations.json` | Totals recomputed from per-run result files for rounds 4 and 5, and summary numbers from their structured results | First act: the 2,000 common Ascension-10 seeds and the 1,600 not used to pick a checkpoint. Full runs: by Ascension, by character, and on the 50 GPT seeds; losses by act. Mid-training evaluations: reward-screen call styles and low-health route agreement | Not recorded |
| `late_training.json` | Sizes, language split and loss weights from the frozen round-4 and round-5 data manifests, with file SHA and coordinates | Round 4: 107,471 sequences, 5,150 updates. Round 5: 106,390 sequences, 5,162 updates. No training examples | Frozen manifests |
| `late_sources.json` | One digest per group of input files behind `late_evaluations.json`: file count, common path, SHA256 over the sorted list of file hashes, and the JSON fields read | Sources only; no per-run outcomes or trajectories | Not applicable |
| `transfer_gap.json` | Summaries behind the gap analysis: takeover results by act, weighted prices of the differences from the teacher, agreement and probe tables. Each number carries its source file name, SHA256 and the fields read | 1,200 Ascension-10 runs; 3,000 seeds for the first act; 200 Ascension-0 runs; reward screens and shops compared per visit. Summaries only, no per-run records | Recorded per source |
| `costs.json` | Resource accounting and API usage behind the cost table, with the public price pages and the date the prices were taken | Training runs, 8,250 teacher demonstration runs, evaluation, 1,000 round-5 runs, and six untrained-GPT settings of 50 runs each | Prices taken 2026-12-12 |
| `gpt_a10_50.json` | Earlier same-seed comparison report, source SHA and cell coordinates | 50 Ascension-10 games per arm | Not recorded in archived source |
| `gpt_400.json` | Completed sweep CSV, source SHA and row numbers; cached comparison JSON separately SHA-pinned | 400 games: eight groups of 50; cached references use the same 50 seeds per Ascension | 2026-12-03 (sweep completed; reference assembly date) |

Round 3 finished at **473/600** full-run wins: A0 **186/200**, A5 **186/200**, A10 **101/200**. Its final general-ability score is **741/853**. Earlier intermediate exports must not replace these final values.

Tables with per-cell sources have an `evaluation` entry; the older summary files (`act1_eval.json`, `combat_fullrun.json`, `gpt_lookup_share.json`) carry file-level metadata instead. Quiz and single-fight tables have their own denominators in the cells; the full-run sample above does not apply to them. Null dates explicitly mean the archived source did not record the evaluation date. Cached-reference assembly dates do not establish when the underlying reference runs occurred.

Run `python -m release_tools.check_report_numbers --output local/report-number-check.json` to extract ratios and percentages from README and REPORT and find exact normalized numeric candidates in `results/`. The command returns 1 for unmatched values. A candidate with the same number is not proof of semantic agreement: verify model, setting, cohort and denominator against its JSON pointer. In particular, HP examples are not evaluation ratios. The release review records unmatched values and semantic exceptions privately for the prose owner.
