# Diagnose a run · `diagnose`

Read the files of a training run and say whether it is healthy, and what to change if not:

```bash
adabmDCA diagnose model                                  # a finished or running run
adabmDCA diagnose model -s check/sampling.json           # with the check of the finished model
adabmDCA diagnose model -l run1 --json                   # a labelled run, full report as JSON
```

It reads `history.csv`, `events.jsonl`, `training.json` and the log (`adabmDCA.log`) of the run in the folder (with `-l`, `<label>_history.csv`, `<label>_events.jsonl`, `<label>_training.json` and `<label>.log`), and, with `-s`, the `sampling.json` written by `adabmDCA sample --plot-sampling-logs` on the finished model. It prints a verdict and the findings behind it:

| Verdict | Meaning |
| --- | --- |
| `healthy` | Nothing above an informational note. Without `-s` the report still carries the note that the training metrics alone cannot show a miscalibrated model, with the command to check it |
| `needs_attention` | At least one warning, such as a run that hit its budget or a sampled Pearson well below the training one |
| `failed` | An error: repeated mixing failures caused by configurations that cannot swap toward the bottom of the ladder, which stopped the run (or made at least three recoveries necessary) |
| `running` | No `training.json` yet, files changed in the last 15 minutes and no end recorded in the log |
| `incomplete` | No `training.json` and no recent output, with nothing else wrong: the run was interrupted or cancelled. A run whose log ends with an error is reported as `needs_attention` (crashed), with the last log lines |

Each finding names the failure of the [diagnostics guide](../algorithms/diagnostics.md) it points to (F1–F8) and the change that guide recommends, as command-line options. The thresholds are the guide's heuristics, so the report also lists the indicators they were computed from.

From Python, `adabmDCA.diagnose_run(run_dir, *, label=None, sampling_json=None)` returns the same report as a dictionary; `--json` prints it. The report has the keys `verdict`, `run_dir`, `label`, `training_kind` (`ptt` or `pcd`), `findings` (each with `severity`, `message`, `action` and, when it applies, the failure `F1`–`F8`), `training` and, with a sampling check, `sampling` (the indicators), `files`, `guide` and, for unfinished, failed or needs-attention runs, `log_tail`.
