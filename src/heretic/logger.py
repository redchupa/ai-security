# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel
from rich.markup import escape

from .config import LOGGER_NAMESPACE, LoggerConfig
from .config import Settings as HereticSettings
from .model import Model
from .plugin import Context, Plugin, load_plugin
from .utils import format_exception, print


@dataclass(frozen=True)
class Event:
    """
    Base class for the events that Heretic sends to logger plugins.

    New event types may be added in the future, so loggers must ignore
    events whose type they don't know.
    """


@dataclass(frozen=True)
class RunStarted(Event):
    """
    The model has been loaded and the scorers are ready, so the original model
    (the baseline) is about to be scored.
    """

    model: str
    # The settings of the run, in JSON-compatible form.
    settings: dict[str, Any]


@dataclass(frozen=True)
class TrialStarted(Event):
    # The number of the trial, as shown on the command line (starting at 1).
    trial: int
    # The modifier's parameters for the trial.
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ScoreRecord:
    name: str
    value: float
    # The score as displayed in the model card.
    display: str


@dataclass(frozen=True)
class ScoresComputed(Event):
    # The number of the trial, or None for the original model.
    trial: int | None
    scores: tuple[ScoreRecord, ...]


@dataclass(frozen=True)
class ResponseRecord:
    # The names of the scorers that used the response.
    scorers: tuple[str, ...]
    system: str
    prompt: str
    response: str


@dataclass(frozen=True)
class ResponsesGenerated(Event):
    """
    The responses that the scorers obtained while scoring a model.
    Only sent to loggers whose `wants_responses` is True.
    """

    # The number of the trial, or None for the original model.
    trial: int | None
    responses: tuple[ResponseRecord, ...]


@dataclass(frozen=True)
class OptimizationFinished(Event):
    # The number of trials in the study, including trials of earlier runs.
    trials: int


class Logger(Plugin, ABC):
    """
    Abstract base class for logger plugins.

    Loggers receive events about a run, such as the scores of each trial,
    and record them somewhere (e.g. in a file). They cannot influence the run.

    Examples: JSON Lines files, experiment trackers.
    """

    @property
    def wants_responses(self) -> bool:
        """
        Whether to send `ResponsesGenerated` events to the logger.
        Defaults to False, because responses are large.
        """
        return False

    @abstractmethod
    def log(self, event: Event) -> None:
        """
        Record the event. Events whose type the logger doesn't handle are ignored.
        """


@dataclass
class LoggerEntry:
    logger: Logger
    name: str
    config: LoggerConfig


class Loggers:
    """
    The loggers of a run. Sends each event to every logger.
    """

    def __init__(self, entries: list[LoggerEntry]) -> None:
        self.entries = entries

    @property
    def want_responses(self) -> bool:
        """Whether any logger wants `ResponsesGenerated` events."""
        return any(entry.logger.wants_responses for entry in self.entries)

    def log(self, event: Event) -> None:
        for entry in list(self.entries):
            if (
                isinstance(event, ResponsesGenerated)
                and not entry.logger.wants_responses
            ):
                continue

            try:
                entry.logger.log(event)
            except Exception as error:
                # A run can take hours, so a failing logger is disabled instead of
                # ending it, and the run is otherwise unaffected.
                print(
                    f"[yellow]Logger [bold]{escape(entry.name)}[/] failed and is disabled: "
                    f"{escape(format_exception(error))}[/]"
                )
                self.entries.remove(entry)


def load_and_init_loggers(settings: HereticSettings, model: Model) -> Loggers:
    """
    Load and instantiate all configured logger plugins,
    then run their initialization hooks.
    """
    entries: list[LoggerEntry] = []
    logger_keys: set[str] = set()

    for config in settings.loggers:
        logger_cls = load_plugin(name=config.plugin, base_class=Logger)
        logger_cls.validate_contract()

        print(
            f"* Loaded: [bold]{logger_cls.__name__}{' - ' + config.instance_name if config.instance_name else ''}[/bold]"
        )

        instance_name = config.instance_name or None

        raw_settings = logger_cls.get_settings_raw(
            settings.model_extra,
            LOGGER_NAMESPACE,
            instance_name,
        )
        logger_settings: BaseModel | None = logger_cls.validate_settings(raw_settings)

        logger = logger_cls(
            heretic_settings=settings,
            settings=logger_settings,
        )

        # Uses underscore to match the TOML namespace format (`logger.<Class>_<instance>`).
        logger_key = (
            logger_cls.__name__
            if not instance_name
            else f"{logger_cls.__name__}_{instance_name}"
        )
        if logger_key in logger_keys:
            raise ValueError(
                f"Duplicate logger instance name: {logger_key}. "
                "Give each instance a unique `instance_name`."
            )
        logger_keys.add(logger_key)

        entries.append(LoggerEntry(logger=logger, name=logger_key, config=config))

    ctx = Context(settings=settings, model=model)

    for entry in entries:
        entry.logger.init(ctx)

    return Loggers(entries)
