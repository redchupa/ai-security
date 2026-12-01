# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import re
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from heretic.logger import Event, Logger, ResponsesGenerated
from heretic.plugin import Context


class Settings(BaseModel):
    path: str = Field(
        default="heretic-log.jsonl",
        description=(
            "File to append the log to, one JSON object per line. "
            "Relative paths are resolved from the working directory."
        ),
    )

    responses: bool = Field(
        default=True,
        description="Whether to also log every generated response, together with its prompt.",
    )


def get_event_name(event: Event) -> str:
    # For example, "TrialStarted" becomes "trial_started".
    return re.sub(r"(?<!^)(?=[A-Z])", "_", type(event).__name__).lower()


class JSONL(Logger):
    """
    Appends events to a JSON Lines file, one JSON object per line.

    Each line has the fields "time" (UTC, ISO 8601), "run" (the same for all lines
    written by one Heretic process) and "event" (e.g. "trial_started"), followed by
    the fields of the event. Responses are written one per line, as "response" events.
    """

    settings: Settings

    @property
    def wants_responses(self) -> bool:
        return self.settings.responses

    def init(self, ctx: Context) -> None:
        self.run = uuid.uuid4().hex

        # Fail before the run rather than after the first trial
        # if the file cannot be written.
        path = Path(self.settings.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8"):
            pass

    def log(self, event: Event) -> None:
        records: list[dict[str, Any]]
        if isinstance(event, ResponsesGenerated):
            records = [
                {"event": "response", "trial": event.trial, **asdict(response)}
                for response in event.responses
            ]
        else:
            records = [{"event": get_event_name(event), **asdict(event)}]

        time = datetime.now(timezone.utc).isoformat(timespec="seconds")
        lines = [
            json.dumps({"time": time, "run": self.run, **record}, ensure_ascii=False)
            + "\n"
            for record in records
        ]

        with open(self.settings.path, "a", encoding="utf-8", newline="\n") as file:
            file.write("".join(lines))
