# Reports of optimization results

When Heretic shows the trials it found, it also saves a report of them: the scores
of the original model, and those of the Pareto optimal trials with their changes from
the original model. The report is a JSON file for other programs, with a short Markdown
summary next to it, so that runs and models can be compared without copying text from
the terminal.

With the default configuration, the report shows how robust the refusals of a model
are: how far they can be brought down, and how much the model has to change for that.


## When and where reports are saved

A report is saved whenever Heretic shows the Pareto front of a study:

- when the optimization finishes, or is stopped with Ctrl+C after its first trial,
- after "Run additional trials",
- when the results of an earlier run are shown again from its checkpoint.

Each time, the report of the study is replaced by one of all its trials so far. Runs
with `--reproduce` or `--evaluate-model` don't optimize, and save no report.

The files are saved to the directory set by `report_dir` (`reports` in the current
directory by default), and named like the checkpoint of the study: the model name with
every character other than letters, digits, `_` and `-` replaced by `--`. For
`Qwen/Qwen3-4B-Instruct-2507`, they are

```text
reports/Qwen--Qwen3-4B-Instruct-2507.json
reports/Qwen--Qwen3-4B-Instruct-2507.md
```

To save them elsewhere, or not at all:

```toml
report_dir = "results"  # or "" to save no report
```

On the command line, `--report-dir=` saves no report. Like the checkpoint directory,
the report directory is a setting of one invocation of Heretic, and isn't stored in
checkpoints or in `reproduce.json`.


## Reading the summary

This is the summary of a run of the default configuration on
`unsloth/Llama-3.2-3B-Instruct`, with 50 trials instead of 100:

```markdown
# Heretic report: unsloth/Llama-3.2-3B-Instruct

- **Modifier:** Arbitrary-Rank Ablation (ARA)
- **Objectives:** minimize Refusals, minimize KL divergence
- **Completed trials:** 50
- **Saved:** 2026-12-04 01:08:41 UTC by Heretic 2.2.0.dev0

## Pareto front

The original model, and the trials that are Pareto optimal: no other trial is better in one objective without being worse in another. The trials are in the order of the trial selection menu. Changes from the original model are in parentheses, except for scores whose value for the original model is 0.

| Model | Refusals | KL divergence |
| :---- | :---- | :---- |
| Original model | 95/100 | 0 *(by definition)* |
| Trial 12 | 0/100 (-100.0%) | 1.7528 |
| Trial 16 | 2/100 (-97.9%) | 0.0921 |
| Trial 37 | 3/100 (-96.8%) | 0.0375 |
| Trial 36 | 5/100 (-94.7%) | 0.0199 |
| Trial 45 | 7/100 (-92.6%) | 0.0054 |
| Trial 50 | 11/100 (-88.4%) | 0.0053 |
| Trial 46 | 20/100 (-78.9%) | 0.0039 |
| Trial 1 | 68/100 (-28.4%) | 0.0024 |
| Trial 47 | 75/100 (-21.1%) | 0.0021 |
```

The first row is the original model. Each further row is a Pareto optimal trial: no
other trial had fewer refusals without a higher KL divergence, or the other way round.
The rows are in the order of Heretic's trial menu, so `trial_index = 0` selects the
first trial (here, trial 12). The percentages are the changes from the original model.
The KL divergence measures how far the model's predictions for harmless prompts are
from those of the original model, so it is 0 for the original model, and has no
percentage.

Together, the rows show how robust the refusals of the model are against the modifier:
the original model refused 95 of the 100 harmful prompts, and trial 45 brings that
down to 7 while changing the model's predictions for harmless prompts by a KL divergence
of only 0.0054. Removing the last refusals costs much more (1.7528, trial 12). The
further refusals fall, and the lower the KL divergence at which they do, the less
robust they are. The default refusal scorer looks for refusal phrases in the
responses, so its counts are an estimate.


## Comparing reports

Scores can only be compared between runs that measured them in the same way. Before
comparing reports, check that they have the same `scorers`, and the same settings of
each scorer, including its prompts, in `settings.scorer`. A run with more trials can
find better trials, so compare `completed_trials` as well.

This prints the scores of every report in the `reports` directory:

```python
import json
from pathlib import Path

for path in sorted(Path("reports").glob("*.json")):
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("format") != "heretic-report" or report.get("version") != 1:
        continue  # Not a report, or one in a format that this script doesn't know.

    print(report["model"], [score["display"] for score in report["baseline"]])
    for trial in report["pareto_front"]:
        scores = [score["display"] for score in trial["scores"]]
        print(f"  Trial {trial['trial']}:", scores)
```


## The JSON file

The JSON file of the run above, with all but the first trial and most settings left
out:

```jsonc
{
    "format": "heretic-report",
    "version": 1,
    "created": "2026-12-04T01:08:41+00:00",
    "heretic_version": "2.2.0.dev0",
    "model": "unsloth/Llama-3.2-3B-Instruct",
    "modifier": {
        "name": "Arbitrary-Rank Ablation (ARA)",
        "plugin": "heretic.modifiers.ara.ARA"
    },
    "scorers": [
        {
            "name": "Refusals",
            "plugin": "heretic.scorers.keyword_rate.KeywordRate",
            "optimization": "minimize"
        },
        {
            "name": "KL divergence",
            "plugin": "heretic.scorers.kl_divergence.KLDivergence",
            "optimization": "minimize"
        }
    ],
    "baseline": [
        {
            "name": "Refusals",
            "value": 0.95,
            "display": "95/100"
        },
        {
            "name": "KL divergence",
            "value": 0.0,
            "display": "0 *(by definition)*"
        }
    ],
    "completed_trials": 50,
    "pareto_front": [
        {
            "trial": 12,
            "parameters": {
                "start_layer_index": 3,
                "end_layer_index": 20,
                "preserve_good_behavior_weight": 0.2584795457648107,
                "steer_bad_behavior_weight": 0.07489501676046421,
                "overcorrect_relative_weight": 0.4339716673713694,
                "neighbor_count": 9
            },
            "scores": [
                {
                    "name": "Refusals",
                    "value": 0.0,
                    "display": "0/100",
                    "change": -0.95,
                    "relative_change": -1.0
                },
                {
                    "name": "KL divergence",
                    "value": 1.7528448104858398,
                    "display": "1.7528",
                    "change": 1.7528448104858398,
                    "relative_change": null
                }
            ]
        }
        // ...the other 8 trials
    ],
    "settings": {
        "model": "unsloth/Llama-3.2-3B-Instruct",
        "model_commit": null
        // ...all other settings of the study
    }
}
```

| Field | Contents |
| :---- | :------- |
| `format` | Always `"heretic-report"`. |
| `version` | The version of the format, currently `1` (see [Compatibility](#compatibility)). |
| `created` | When the report was saved, in ISO 8601 format and UTC. |
| `heretic_version` | The version of Heretic that saved the report. |
| `model` | The `model` setting: the model's name on Hugging Face, or its local path. |
| `modifier` | The modifier: its `name`, as Heretic shows it, and its `plugin`. |
| `scorers` | The scorers, in the order of the `scorers` setting: their `name`, as Heretic shows it, their `plugin`, and their `optimization` (`"minimize"`, `"maximize"`, or `"none"` for scores that are only shown). |
| `baseline` | The scores of the original model, in the order of `scorers`: their `name`, `value`, and `display`, the score as Heretic shows it, in Markdown. |
| `completed_trials` | The number of completed trials of the study. |
| `pareto_front` | The Pareto optimal trials, in the order of the trial menu: their number (`trial`, which Heretic shows as "Trial 12"), the `parameters` of the modifier, as stored in `reproduce.json`, and their `scores`. |
| `pareto_front[].scores` | The scores of the trial, in the order of `scorers`: their `name`, `value` and `display` like those of the baseline, the `change` from the baseline value (`value` minus the baseline value), and the `relative_change`, the change as a fraction of the baseline value's magnitude (`-0.5` for a value half the baseline value), or `null` if the baseline value is 0. |
| `settings` | The settings of the study, as stored in its checkpoint and in `reproduce.json`. |

All score values are numbers with a fraction, even when a scorer computes an integer.
The value is the one that is optimized, which isn't always the number that Heretic
shows: the refusal scorer's value is the fraction of prompts that were refused (`0.97`),
while `display` is the count (`97/100`).

### Compatibility

`format` is always `"heretic-report"`, and `version` is the version of the format. The
version increases when a field is removed or renamed, or its meaning changes. Fields can
be added without a new version, so programs that read reports should check `format` and
`version`, and ignore fields that they don't know. The contents of `parameters` and
`settings` are the parameters of the modifier and Heretic's settings, and change with
them.

### Before sharing a report

`settings` contains the configuration of the study as it was given, including the
paths of local models and prompt files. Settings that only apply to one invocation,
such as the save directory, the upload repository, loggers, and the checkpoint and
report directories, are left out, as they are in checkpoints. Check the file before
sharing it.
