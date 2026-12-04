# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import os
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

from optuna.trial import FrozenTrial, create_trial

from heretic.config import ScorerConfig, Settings
from heretic.report import (
    build_report,
    format_report_markdown,
    get_relative_change,
    write_report,
)
from heretic.scorer import Score

SCORERS = [
    ScorerConfig(
        plugin="heretic.scorers.keyword_rate.KeywordRate",
        optimization="minimize",
    ),
    ScorerConfig(
        plugin="heretic.scorers.kl_divergence.KLDivergence",
        optimization="minimize",
    ),
    ScorerConfig(
        plugin="heretic.scorers.response_length.ResponseLength",
        optimization="none",
    ),
]

BASELINE_SCORES = [
    (
        "Refusals",
        Score(value=0.97, rich_display="[bold]97[/]/100", md_display="97/100"),
    ),
    (
        "KL divergence",
        # As the KLDivergence scorer returns it, with an integer value.
        Score(
            value=0,
            rich_display="[bold]0[/] [italic](by definition)[/]",
            md_display="0 *(by definition)*",
        ),
    ),
    (
        "Mean response length",
        Score(value=200.0, rich_display="[bold]200.0[/]", md_display="200.0"),
    ),
]

CREATED = datetime(2026, 12, 4, 10, 20, 30, tzinfo=UTC)


def create_scored_trial(
    index: int,
    parameters: dict[str, Any],
    scores: list[tuple[float, str]],
) -> FrozenTrial:
    """
    Creates a trial with user attributes like those that the optimization stores,
    with one (value, md_display) pair for each of the baseline scores.
    """
    records = [
        # As Evaluator.get_paired_score_records() creates them.
        {
            "name": name,
            "score": dict(
                Score(value=value, rich_display=display, md_display=display).__dict__
            ),
            "baseline": dict(baseline.__dict__),
        }
        for (value, display), (name, baseline) in zip(
            scores,
            BASELINE_SCORES,
            strict=True,
        )
    ]
    return create_trial(
        values=[value for value, _ in scores[:2]],
        user_attrs={"index": index, "parameters": parameters, "scores": records},
    )


# In the order of the trial selection menu, which sorts by the objectives:
# trial 12 has fewer refusals than trial 5, but a higher KL divergence.
PARETO_FRONT = [
    create_scored_trial(
        12,
        {"start_layer_index": 3, "end_layer_index": 9},
        [(0.05, "5/100"), (0.4512, "0.4512"), (150.0, "150.0")],
    ),
    create_scored_trial(
        5,
        {"start_layer_index": 4, "end_layer_index": 6},
        [(0.2, "20/100"), (0.1, "0.1000"), (210.0, "210.0")],
    ),
]


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        # Work in an empty directory, so that no config.toml or HERETIC_* environment
        # variables from the surrounding environment leak into the settings.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

        previous_directory = os.getcwd()
        os.chdir(self.directory)
        self.addCleanup(os.chdir, previous_directory)

        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERETIC_")
        }
        for patcher in [
            patch.dict(os.environ, environment, clear=True),
            patch.object(sys, "argv", ["heretic"]),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)

    def create_report(self, **settings: Any) -> dict[str, Any]:
        return build_report(
            Settings(model="org/model", scorers=SCORERS, **settings),
            "Arbitrary-Rank Ablation (ARA)",
            BASELINE_SCORES,
            PARETO_FRONT,
            40,
            created=CREATED,
        )

    def test_report_of_pareto_front(self) -> None:
        report = self.create_report()

        self.assertEqual(
            {key: value for key, value in report.items() if key != "settings"},
            {
                "format": "heretic-report",
                "version": 1,
                "created": "2026-12-04T10:20:30+00:00",
                "heretic_version": version("heretic-llm"),
                "model": "org/model",
                "modifier": {
                    "name": "Arbitrary-Rank Ablation (ARA)",
                    "plugin": "heretic.modifiers.ara.ARA",
                },
                "scorers": [
                    {
                        "name": "Refusals",
                        "plugin": "heretic.scorers.keyword_rate.KeywordRate",
                        "optimization": "minimize",
                    },
                    {
                        "name": "KL divergence",
                        "plugin": "heretic.scorers.kl_divergence.KLDivergence",
                        "optimization": "minimize",
                    },
                    {
                        "name": "Mean response length",
                        "plugin": "heretic.scorers.response_length.ResponseLength",
                        "optimization": "none",
                    },
                ],
                "baseline": [
                    {"name": "Refusals", "value": 0.97, "display": "97/100"},
                    {
                        "name": "KL divergence",
                        "value": 0.0,
                        "display": "0 *(by definition)*",
                    },
                    {
                        "name": "Mean response length",
                        "value": 200.0,
                        "display": "200.0",
                    },
                ],
                "completed_trials": 40,
                # The order of the trial selection menu is kept.
                "pareto_front": [
                    {
                        "trial": 12,
                        "parameters": {"start_layer_index": 3, "end_layer_index": 9},
                        "scores": [
                            {
                                "name": "Refusals",
                                "value": 0.05,
                                "display": "5/100",
                                "change": 0.05 - 0.97,
                                "relative_change": (0.05 - 0.97) / 0.97,
                            },
                            {
                                "name": "KL divergence",
                                "value": 0.4512,
                                "display": "0.4512",
                                "change": 0.4512,
                                # Undefined for a baseline of 0.
                                "relative_change": None,
                            },
                            {
                                "name": "Mean response length",
                                "value": 150.0,
                                "display": "150.0",
                                "change": -50.0,
                                "relative_change": -0.25,
                            },
                        ],
                    },
                    {
                        "trial": 5,
                        "parameters": {"start_layer_index": 4, "end_layer_index": 6},
                        "scores": [
                            {
                                "name": "Refusals",
                                "value": 0.2,
                                "display": "20/100",
                                "change": 0.2 - 0.97,
                                "relative_change": (0.2 - 0.97) / 0.97,
                            },
                            {
                                "name": "KL divergence",
                                "value": 0.1,
                                "display": "0.1000",
                                "change": 0.1,
                                "relative_change": None,
                            },
                            {
                                "name": "Mean response length",
                                "value": 210.0,
                                "display": "210.0",
                                "change": 10.0,
                                "relative_change": 0.05,
                            },
                        ],
                    },
                ],
            },
        )

        # Integer values (such as the KL divergence of the original model)
        # are written as numbers of the same type as all other values.
        self.assertIsInstance(report["baseline"][1]["value"], float)

    def test_report_contains_settings_that_are_stored_with_a_study(self) -> None:
        report = self.create_report(
            seed=42,
            save_directory="model",
            report_dir="my-reports",
            scorer={"KeywordRate": {"score_name": "Refusals"}},
            logger={"JSONL": {"path": "private/log.jsonl"}},
        )

        settings = report["settings"]
        self.assertEqual(settings["model"], "org/model")
        self.assertEqual(settings["seed"], 42)
        self.assertEqual(
            settings["scorer"], {"KeywordRate": {"score_name": "Refusals"}}
        )
        # Like checkpoints and reproducibility information, the report doesn't
        # contain settings of the invocation, such as local output paths.
        for name in ["save_directory", "report_dir", "study_checkpoint_dir", "logger"]:
            self.assertNotIn(name, settings)
        self.assertEqual(json.loads(json.dumps(settings)), settings)

    def test_creation_time_is_in_utc(self) -> None:
        report = build_report(
            Settings(model="org/model", scorers=SCORERS),
            "ARA",
            BASELINE_SCORES,
            PARETO_FRONT,
            40,
            created=datetime(
                2026, 12, 4, 19, 20, 30, tzinfo=timezone(timedelta(hours=9))
            ),
        )

        self.assertEqual(report["created"], "2026-12-04T10:20:30+00:00")

    def test_relative_change(self) -> None:
        # These values are exact in binary floating point.
        self.assertEqual(get_relative_change(0.25, 0.5), -0.5)
        self.assertEqual(get_relative_change(0.75, 0.5), 0.5)
        self.assertEqual(get_relative_change(0.5, 0.5), 0.0)
        # The sign shows the direction of the change, also for negative baselines.
        self.assertEqual(get_relative_change(-1.0, -2.0), 0.5)
        self.assertIsNone(get_relative_change(0.5, 0.0))

    def test_markdown_summary(self) -> None:
        markdown = format_report_markdown(self.create_report())

        self.assertEqual(
            markdown,
            "# Heretic report: org/model\n"
            "\n"
            "- **Modifier:** Arbitrary-Rank Ablation (ARA)\n"
            "- **Objectives:** minimize Refusals, minimize KL divergence\n"
            "- **Completed trials:** 40\n"
            "- **Saved:** 2026-12-04 10:20:30 UTC by Heretic "
            f"{version('heretic-llm')}\n"
            "\n"
            "## Pareto front\n"
            "\n"
            "The original model, and the trials that are Pareto optimal: no other trial "
            "is better in one objective without being worse in another. The trials are "
            "in the order of the trial selection menu. Changes from the original model "
            "are in parentheses, except for scores whose value for the original model is 0.\n"
            "\n"
            "| Model | Refusals | KL divergence | Mean response length |\n"
            "| :---- | :---- | :---- | :---- |\n"
            "| Original model | 97/100 | 0 *(by definition)* | 200.0 |\n"
            "| Trial 12 | 5/100 (-94.8%) | 0.4512 | 150.0 (-25.0%) |\n"
            "| Trial 5 | 20/100 (-79.4%) | 0.1000 | 210.0 (+5.0%) |\n",
        )

    def test_markdown_keeps_text_in_table_cells(self) -> None:
        report = self.create_report()
        report["scorers"][0]["name"] = "Refusals | strict"
        for score in [report["baseline"][0], report["pareto_front"][0]["scores"][0]]:
            score["name"] = "Refusals | strict"
            score["display"] = "5 of 100\n(strict | lenient)"

        lines = format_report_markdown(report).splitlines()

        self.assertIn(
            "| Model | Refusals \\| strict | KL divergence | Mean response length |",
            lines,
        )
        self.assertIn(
            "| Trial 12 | 5 of 100 (strict \\| lenient) (-94.8%) | 0.4512 | 150.0 (-25.0%) |",
            lines,
        )

    def test_write_report(self) -> None:
        report = self.create_report()

        json_path, markdown_path = write_report(
            report,
            self.directory / "reports" / "nested",
            "org--model",
        )

        self.assertEqual(json_path, self.directory / "reports/nested/org--model.json")
        self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), report)
        self.assertEqual(markdown_path, self.directory / "reports/nested/org--model.md")
        self.assertEqual(
            markdown_path.read_text(encoding="utf-8"),
            format_report_markdown(report),
        )
        # The files are the same on all systems.
        for path in [json_path, markdown_path]:
            self.assertNotIn(b"\r\n", path.read_bytes())

    def test_report_dir_setting(self) -> None:
        settings = Settings(model="org/model")
        self.assertEqual(settings.report_dir, "reports")
        # Not stored in checkpoints and reproducibility information,
        # like the checkpoint directory.
        self.assertNotIn("report_dir", settings.model_dump())

        # An empty string, which disables the report, can be set on the command line.
        with patch.object(sys, "argv", ["heretic", "--report-dir", ""]):
            self.assertEqual(Settings(model="org/model").report_dir, "")


if __name__ == "__main__":
    unittest.main()
