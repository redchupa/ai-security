# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from optuna.trial import FrozenTrial

from .config import Settings
from .scorer import Score

# Identifies report files, for tools that read them.
REPORT_FORMAT = "heretic-report"

# The version of the report format, documented in docs/report.md. It is incremented
# when a field is removed or renamed, or its meaning changes. Fields can be added
# without incrementing it, so readers must ignore fields that they don't know.
REPORT_VERSION = 1


def get_relative_change(value: float, baseline: float) -> float | None:
    """
    Returns the change from the baseline as a fraction of the baseline's magnitude
    (e.g. -0.5 if the value is half the baseline), or None if the baseline is 0.
    """
    if baseline == 0:
        return None
    return (value - baseline) / abs(baseline)


def build_report(
    settings: Settings,
    modifier_name: str,
    baseline_scores: list[tuple[str, Score]],
    pareto_front: list[FrozenTrial],
    completed_trials: int,
    created: datetime | None = None,
) -> dict[str, Any]:
    """
    Builds the report of an optimization run: the scores of the original model
    (the baseline), and those of the Pareto optimal trials, with their changes
    from the baseline. The trials keep the order of `pareto_front`, which is
    the order of the trial selection menu.
    """

    if created is None:
        created = datetime.now(UTC)

    baseline_values = {name: float(score.value) for name, score in baseline_scores}

    trials = []
    for trial in pareto_front:
        scores = []
        # The scores of a trial are those of the scorers of the study,
        # which are the scorers that produced the baseline scores.
        for record in trial.user_attrs["scores"]:
            name = record["name"]
            value = float(record["score"]["value"])
            baseline = baseline_values[name]
            scores.append(
                {
                    "name": name,
                    "value": value,
                    "display": record["score"]["md_display"],
                    "change": value - baseline,
                    "relative_change": get_relative_change(value, baseline),
                }
            )

        trials.append(
            {
                "trial": trial.user_attrs["index"],
                "parameters": trial.user_attrs["parameters"],
                "scores": scores,
            }
        )

    return {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "created": created.astimezone(UTC).isoformat(timespec="seconds"),
        "heretic_version": version("heretic-llm"),
        "model": settings.model,
        # Only a single modifier can currently be applied.
        "modifier": {
            "name": modifier_name,
            "plugin": settings.modifiers[0].plugin,
        },
        # The evaluator scores in the order of the configured scorers,
        # so the baseline scores have the same order.
        "scorers": [
            {
                "name": name,
                "plugin": config.plugin,
                "optimization": config.optimization,
            }
            for config, (name, _) in zip(
                settings.scorers,
                baseline_scores,
                strict=True,
            )
        ],
        "baseline": [
            {
                "name": name,
                "value": float(score.value),
                "display": score.md_display,
            }
            for name, score in baseline_scores
        ],
        "completed_trials": completed_trials,
        "pareto_front": trials,
        "settings": settings.model_dump(mode="json"),
    }


def format_report_markdown(report: dict[str, Any]) -> str:
    """
    Formats a report as a short Markdown summary: the run, and a table with
    the scores of the original model and of the Pareto optimal trials.
    """

    def cell(text: str) -> str:
        # Keeps the text in its table cell.
        return " ".join(text.split()).replace("|", "\\|")

    def score_cell(score: dict[str, Any] | None) -> str:
        if score is None:
            return ""
        text = score["display"]
        if score["relative_change"] is not None:
            text += f" ({score['relative_change']:+.1%})"
        return cell(text)

    names = [scorer["name"] for scorer in report["scorers"]]

    baseline = {score["name"]: score for score in report["baseline"]}
    rows = [
        [
            "Original model",
            *(
                cell(baseline[name]["display"]) if name in baseline else ""
                for name in names
            ),
        ]
    ]
    for trial in report["pareto_front"]:
        scores = {score["name"]: score for score in trial["scores"]}
        rows.append(
            [
                f"Trial {trial['trial']}",
                *(score_cell(scores.get(name)) for name in names),
            ]
        )

    objectives = ", ".join(
        f"{scorer['optimization']} {scorer['name']}"
        for scorer in report["scorers"]
        if scorer["optimization"] != "none"
    )
    created = datetime.fromisoformat(report["created"]).astimezone(UTC)

    lines = [
        f"# Heretic report: {report['model']}",
        "",
        f"- **Modifier:** {report['modifier']['name']}",
        f"- **Objectives:** {objectives}",
        f"- **Completed trials:** {report['completed_trials']}",
        f"- **Saved:** {created:%Y-%m-%d %H:%M:%S} UTC by Heretic {report['heretic_version']}",
        "",
        "## Pareto front",
        "",
        (
            "The original model, and the trials that are Pareto optimal: no other trial "
            "is better in one objective without being worse in another. The trials are "
            "in the order of the trial selection menu. Changes from the original model "
            "are in parentheses, except for scores whose value for the original model is 0."
        ),
        "",
        "| Model | " + " | ".join(cell(name) for name in names) + " |",
        "| :---- |" + " :---- |" * len(names),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]

    return "\n".join(lines) + "\n"


def write_report(
    report: dict[str, Any],
    directory: str | Path,
    name: str,
) -> tuple[Path, Path]:
    """
    Writes the report to `<directory>/<name>.json` and its Markdown summary
    to `<directory>/<name>.md`, creating the directory if necessary.
    Returns the paths of the two files.
    """

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    json_path = directory / f"{name}.json"
    json_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    markdown_path = directory / f"{name}.md"
    markdown_path.write_text(
        format_report_markdown(report),
        encoding="utf-8",
        newline="\n",
    )

    return json_path, markdown_path
