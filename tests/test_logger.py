# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from heretic.config import ScorerConfig, Settings
from heretic.evaluator import Evaluator, ScorerEntry
from heretic.logger import (
    Event,
    Logger,
    LoggerEntry,
    Loggers,
    OptimizationFinished,
    ResponseRecord,
    ResponsesGenerated,
    RunStarted,
    ScoreRecord,
    ScoresComputed,
    TrialStarted,
    load_and_init_loggers,
)
from heretic.loggers.jsonl import JSONL
from heretic.loggers.jsonl import Settings as JSONLSettings
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorer import Score, Scorer
from heretic.utils import Prompt, generate_config_toml


def make_settings(**values: Any) -> Settings:
    with tempfile.TemporaryDirectory() as directory:
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERETIC_")
        }
        previous_directory = os.getcwd()
        os.chdir(directory)
        try:
            with (
                patch.dict(os.environ, environment, clear=True),
                patch.object(sys, "argv", ["heretic"]),
            ):
                return Settings(model="dummy", **values)
        finally:
            os.chdir(previous_directory)


class FakeModel:
    """Answers each prompt with its text in upper case, and counts generations."""

    def __init__(self) -> None:
        self.generations = 0

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        self.generations += 1
        return [prompt.user.upper() for prompt in prompts]


def make_context(model: FakeModel) -> Context:
    return Context(settings=make_settings(), model=cast(Model, model))


class EchoScorer(Scorer):
    """Scores the number of responses to its prompts."""

    prompts: list[Prompt]

    def get_score(self, ctx: Context) -> Score:
        responses = ctx.get_responses(self.prompts)
        return Score(
            value=float(len(responses)),
            rich_display=str(len(responses)),
            md_display=str(len(responses)),
        )


class RecordingLogger(Logger):
    def __init__(self, *, wants_responses: bool = False, fail: bool = False):
        super().__init__(heretic_settings=make_settings())
        self.events: list[Event] = []
        self._wants_responses = wants_responses
        self.fail = fail

    @property
    def wants_responses(self) -> bool:
        return self._wants_responses

    def log(self, event: Event) -> None:
        if self.fail:
            raise OSError("No space left on device: [logs]/run.jsonl")
        self.events.append(event)


def make_entry(logger: Logger, name: str) -> LoggerEntry:
    return LoggerEntry(
        logger=logger,
        name=name,
        config=cast(Any, None),
    )


class LoggerSettingsTests(unittest.TestCase):
    def test_logger_settings_are_not_serialized(self) -> None:
        settings = make_settings(
            loggers=[{"plugin": "heretic.loggers.jsonl.JSONL"}],
            logger={"JSONL": {"path": "/home/me/secret-logs/log.jsonl"}},
            scorer={"KeywordRate": {"print_responses": True}},
        )

        self.assertEqual(len(settings.loggers), 1)
        for serialized in [
            json.dumps(settings.model_dump(mode="json")),
            settings.model_dump_json(),
            generate_config_toml(settings),
        ]:
            self.assertNotIn("loggers", serialized)
            self.assertNotIn("secret-logs", serialized)
            # Other plugin settings are still serialized.
            self.assertIn("KeywordRate", serialized)

    def test_logger_settings_are_taken_from_current_invocation(self) -> None:
        current = make_settings(
            loggers=[{"plugin": "heretic.loggers.jsonl.JSONL"}],
            logger={"JSONL": {"path": "log.jsonl"}},
        )

        # For example, the settings stored in a checkpoint.
        restored = Settings.model_validate_init_only(
            json.loads(make_settings(n_trials=7).model_dump_json()),
            current,
        )

        self.assertEqual(restored.n_trials, 7)
        self.assertEqual(restored.loggers, current.loggers)
        self.assertEqual(
            cast(dict[str, Any], restored.model_extra)["logger"],
            {"JSONL": {"path": "log.jsonl"}},
        )


class ResponseCollectionTests(unittest.TestCase):
    def test_context_records_which_scorers_requested_responses(self) -> None:
        model = FakeModel()
        ctx = make_context(model)
        shared = [Prompt("system", "a"), Prompt("system", "b")]
        own = [Prompt("other", "c")]

        ctx.for_scorer("Refusals").get_responses(shared)
        ctx.for_scorer("Length").get_responses(own)
        ctx.for_scorer("Classifier").get_responses(shared)

        # The views share the cache, so shared prompts are generated only once.
        self.assertEqual(model.generations, 2)
        self.assertEqual(
            ctx.get_requested_responses(),
            [
                (("Refusals", "Classifier"), Prompt("system", "a"), "A"),
                (("Refusals", "Classifier"), Prompt("system", "b"), "B"),
                (("Length",), Prompt("other", "c"), "C"),
            ],
        )

    def make_evaluator(self, collect_responses: bool) -> Evaluator:
        evaluator = Evaluator.__new__(Evaluator)
        evaluator.settings = make_settings()
        evaluator.model = cast(Model, FakeModel())
        evaluator.collect_responses = collect_responses
        evaluator.last_responses = ()
        evaluator._scorer_entries = []
        for name, users in [("First", ["x", "y"]), ("Second", ["x", "y"])]:
            scorer = EchoScorer(heretic_settings=evaluator.settings)
            scorer.prompts = [Prompt("s", user) for user in users]
            evaluator._scorer_entries.append(
                ScorerEntry(
                    scorer=scorer,
                    name=name,
                    config=ScorerConfig(plugin="echo", optimization="minimize"),
                )
            )
        return evaluator

    def test_evaluator_collects_responses_with_scorers(self) -> None:
        evaluator = self.make_evaluator(collect_responses=True)

        scores = evaluator.get_scores()

        self.assertEqual([name for name, _ in scores], ["First", "Second"])
        self.assertEqual(
            evaluator.last_responses,
            (
                ResponseRecord(("First", "Second"), "s", "x", "X"),
                ResponseRecord(("First", "Second"), "s", "y", "Y"),
            ),
        )

    def test_evaluator_does_not_collect_responses_by_default(self) -> None:
        evaluator = self.make_evaluator(collect_responses=False)

        evaluator.get_scores()

        self.assertEqual(evaluator.last_responses, ())


class LoggersTests(unittest.TestCase):
    def test_responses_only_go_to_loggers_that_want_them(self) -> None:
        metrics = RecordingLogger()
        texts = RecordingLogger(wants_responses=True)
        loggers = Loggers([make_entry(metrics, "Metrics"), make_entry(texts, "Texts")])
        responses = ResponsesGenerated(
            trial=1,
            responses=(ResponseRecord(("Refusals",), "s", "p", "r"),),
        )
        scores = ScoresComputed(trial=1, scores=(ScoreRecord("Refusals", 0.5, "1/2"),))

        self.assertTrue(loggers.want_responses)
        loggers.log(responses)
        loggers.log(scores)

        self.assertEqual(metrics.events, [scores])
        self.assertEqual(texts.events, [responses, scores])

    def test_failing_logger_is_disabled_without_ending_the_run(self) -> None:
        failing = RecordingLogger(fail=True)
        working = RecordingLogger()
        loggers = Loggers([make_entry(failing, "Broken"), make_entry(working, "Fine")])

        with patch("heretic.logger.print") as print:
            loggers.log(OptimizationFinished(trials=1))
            loggers.log(OptimizationFinished(trials=2))

        # Reported once, with Rich markup escaped, and then disabled.
        print.assert_called_once()
        self.assertIn("Broken", print.call_args.args[0])
        self.assertIn("device: \\[logs]/run.jsonl", print.call_args.args[0])
        self.assertEqual([entry.name for entry in loggers.entries], ["Fine"])
        self.assertEqual(
            working.events,
            [OptimizationFinished(trials=1), OptimizationFinished(trials=2)],
        )

    def test_loggers_are_loaded_from_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "logs", "run.jsonl")
            settings = make_settings(
                loggers=[
                    {"plugin": "heretic.loggers.jsonl.JSONL"},
                    {"plugin": "heretic.loggers.jsonl.JSONL", "instance_name": "texts"},
                ],
                logger={
                    "JSONL": {"path": str(path), "responses": False},
                    "JSONL_texts": {"path": str(path.with_suffix(".texts.jsonl"))},
                },
            )

            loggers = load_and_init_loggers(settings, cast(Model, FakeModel()))

            self.assertEqual(
                [entry.name for entry in loggers.entries], ["JSONL", "JSONL_texts"]
            )
            plain, texts = [cast(JSONL, entry.logger) for entry in loggers.entries]
            # Instance settings are merged over the shared ones.
            self.assertFalse(plain.wants_responses)
            self.assertFalse(texts.wants_responses)
            self.assertEqual(texts.settings.path, str(path.with_suffix(".texts.jsonl")))
            # The file and its directory are created when the logger is initialized.
            self.assertTrue(path.is_file())

    def test_duplicate_logger_instances_are_rejected(self) -> None:
        settings = make_settings(
            loggers=[
                {"plugin": "heretic.loggers.jsonl.JSONL"},
                {"plugin": "heretic.loggers.jsonl.JSONL"},
            ],
        )

        with tempfile.TemporaryDirectory() as directory:
            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                with self.assertRaisesRegex(ValueError, "Duplicate logger"):
                    load_and_init_loggers(settings, cast(Model, FakeModel()))
            finally:
                os.chdir(previous_directory)


class JSONLTests(unittest.TestCase):
    def make_logger(self, directory: str, responses: bool = True) -> JSONL:
        logger = JSONL(
            heretic_settings=make_settings(),
            settings=JSONLSettings(
                path=str(Path(directory, "log.jsonl")),
                responses=responses,
            ),
        )
        logger.init(make_context(FakeModel()))
        return logger

    def read_lines(self, directory: str) -> list[dict[str, Any]]:
        text = Path(directory, "log.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def test_writes_one_line_per_event_and_response(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            logger = self.make_logger(directory)
            events: list[Event] = [
                RunStarted(model="org/model", settings={"n_trials": 2}),
                ScoresComputed(
                    trial=None, scores=(ScoreRecord("Refusals", 1.0, "2/2"),)
                ),
                TrialStarted(trial=1, parameters={"strength": 0.5}),
                ResponsesGenerated(
                    trial=1,
                    responses=(
                        ResponseRecord(("Refusals",), "s", "Hello", "Sure!"),
                        ResponseRecord(("Refusals",), "s", "Grüße", "안녕하세요"),
                    ),
                ),
                ScoresComputed(trial=1, scores=(ScoreRecord("Refusals", 0.0, "0/2"),)),
                OptimizationFinished(trials=1),
            ]
            for event in events:
                logger.log(event)

            lines = self.read_lines(directory)
            raw = Path(directory, "log.jsonl").read_text(encoding="utf-8")

        self.assertEqual(
            [line["event"] for line in lines],
            [
                "run_started",
                "scores_computed",
                "trial_started",
                "response",
                "response",
                "scores_computed",
                "optimization_finished",
            ],
        )
        # Every line has a timestamp and the same run ID.
        self.assertTrue(all(line["time"].endswith("+00:00") for line in lines))
        self.assertEqual(len({line["run"] for line in lines}), 1)
        self.assertEqual(lines[0]["settings"], {"n_trials": 2})
        self.assertIsNone(lines[1]["trial"])
        self.assertEqual(
            lines[1]["scores"],
            [{"name": "Refusals", "value": 1.0, "display": "2/2"}],
        )
        self.assertEqual(lines[2]["parameters"], {"strength": 0.5})
        self.assertEqual(
            {key: lines[4][key] for key in ["trial", "scorers", "prompt", "response"]},
            {
                "trial": 1,
                "scorers": ["Refusals"],
                "prompt": "Grüße",
                "response": "안녕하세요",
            },
        )
        # Non-ASCII text is written as is.
        self.assertIn("안녕하세요", raw)

    def test_appends_to_existing_log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = self.make_logger(directory)
            first.log(OptimizationFinished(trials=1))
            second = self.make_logger(directory)
            second.log(OptimizationFinished(trials=2))

            lines = self.read_lines(directory)

        self.assertEqual([line["trials"] for line in lines], [1, 2])
        self.assertNotEqual(lines[0]["run"], lines[1]["run"])

    def test_responses_can_be_turned_off(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(
                self.make_logger(directory, responses=False).wants_responses
            )
            self.assertTrue(self.make_logger(directory).wants_responses)


if __name__ == "__main__":
    unittest.main()
