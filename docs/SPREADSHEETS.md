# The prepared tables

Every sheet is a CSV in `<output>/spreadsheets/`, written from the same
per-subject records in `analysis.json`. A cell is what a generated tool computed
or what the run recorded; nothing in these files is a judgment.

## Conventions

- **Subject** is the audited unit: a window id with `--windows`, otherwise the
  user. **User** is the account the window belongs to, so several rows can share
  one user.
- **Metric id** is `<task_id>::<summary key>`. The task id comes from the
  Decomposer and is stable across a tool repair; the key is the tool's own
  summary key.
- An **empty cell** means the quantity is unknown for that subject -- usually
  because the check did not run for it. A **zero** means the tool ran and
  measured zero. Group columns (`groups[x]`) are filled with zero for every
  subject whose check ran, because a group the tool did not name did not occur.
- **Assessment** is the tool's own word for how the window compares with the
  subject's own history: `above average`, `below average`, `first time`,
  `within normal range`, the tool's own phrasing, `counted` (a declarative
  query reported a quantity and no assessment), `observed` / `none observed`
  (a filtered query did or did not match), or `not performed`. It is a
  measurement, never a judgment: the Tool Builder is told not to call anything
  malicious, suspicious or untrusted, and the reviewer rejects a tool that does.
  `needs_attention` marks `above average`, `below average`, `first time` and
  `observed`.
- **Rank** 1 is the largest value; ties share the better rank. **Percentile** is
  the share of subjects at or below the value, so the largest is always 100.
  **Share of total** is reported only where values add up (no negatives, a
  positive total). All of them cover the subjects whose analysis completed.
- Text cells beginning with `=`, `+`, `-` or `@` carry a leading apostrophe, so
  untrusted log content cannot run as a spreadsheet formula. Numbers are
  formatted by this program and never quoted.

## Sheets

| Sheet | Grain | What it answers |
|---|---|---|
| `subjects.csv` | one subject | How big is this window, how much of it was checked, how many checks stood out, and (with a question) the answer. |
| `users.csv` | one user | The same summed over that user's windows. |
| `checks.csv` | one sub-task | What the Decomposer asked for, which tool computes it, whether the tool passed its invocation tests and accuracy review, and how the run turned out for it. |
| `findings.csv` | subject x check | The finding exactly as the tool reported it, with its evidence id and supporting event ids. |
| `metrics_long.csv` | subject x metric | Every computed value with the subject's rank, percentile, z-score and share. **Build pivot tables from this one.** |
| `metric_stats.csv` | one metric | Its distribution across the run: min, median, mean, p90, max, stdev, total, how many subjects did it at all, and who holds the largest values. |
| `subject_by_check.csv` | subject x check | The assessment matrix -- the whole audit at a glance. |
| `check_by_subject.csv` | check x subject | The same transposed: how one check turned out for everybody. |
| `subject_by_metric.csv` | subject x metric | Every measured quantity, one column each. |
| `metric_by_subject.csv` | metric x subject | The same transposed. |
| `subject_by_activity.csv` | subject x activity | Records in the window per activity category, the same per day, and the whole history for comparison. |
| `activity_by_subject.csv` | activity x subject | Window record counts transposed. |

With `--executor-mode`, three more:

| Sheet | Grain | What it answers |
|---|---|---|
| `answers.csv` | one subject | The answer, whether the Executors agreed, how many debate rounds it took, how many checks bore which way, and the reasoning. |
| `answer_by_check.csv` | subject x check | How each check bears on the question: supports, contradicts, neutral, not performed. |
| `answer_findings.csv` | subject x check | The Executors' own table rows, with the evidence they cited. |

## Reading a matrix

`subject_by_check.csv` is the fastest way in. A row of `within normal range`
with one `above average` says where to look; a row with several `not performed`
says the window had nothing of those activity types, which is a fact about
coverage rather than about the subject. Then `findings.csv` for the sentence
behind a cell, and `metrics_long.csv` for where that subject sits among the
others on the quantity behind it.

`metric_stats.csv` reads the other way round: `nonzero_subjects` separates "this
subject did the most of something everyone does" from "this subject is the only
one doing it", and those are different findings.

## Feeding them back to the model

With `--executor-mode`, each Executor receives its subject's row and, for each
metric, the cohort distribution together with that subject's place in it -- not
the CSVs themselves -- plus the question and, with `--executor-context FILE`,
the operator's notes on the environment. PROMPTS.md lists every key of every
request. `--max-executor-metrics` bounds how many metric rows are
carried; the most distinctive are kept, restored to the Decomposer's check
order, and the number omitted is stated in the request. Evidence ids appear only
in the evidence list, where the per-request aliasing can rewrite them, so a
citation always resolves.
