# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import atexit
import re
import sys
import threading
from typing import Any

import rich
import tqdm
import tqdm.auto
from rich.console import RenderableType
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    Task,
    TaskID,
    TextColumn,
)
from rich.text import Text

# Stands in for the bar when tqdm formats the text of a bar.
BAR = "\0"

# The bar in a tqdm bar format, e.g. "{bar}" or "{bar:10}".
BAR_FIELD = re.compile(r"\{bar(?:[:!][^{}]*)?\}")


class DiscardingFile:
    """
    The file that tqdm writes its bars to. It discards them, because Rich displays
    the bars instead, but tells tqdm whether the actual stream is a terminal,
    because tqdm disables bars that wouldn't be shown in one.
    """

    def __init__(self, file: Any):
        self.file = file

    def write(self, text: str) -> None:
        pass

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return self.file.isatty()


class OptionalBarColumn(ProgressColumn):
    """
    Displays a bar for the tqdm bars whose format contains one.
    """

    def __init__(self):
        super().__init__()
        self.bar_column = BarColumn()

    def render(self, task: Task) -> RenderableType:
        return self.bar_column.render(task) if task.fields["bar"] else Text()


# Rich can only display one live display at a time, but tqdm bars can exist at the
# same time, also in different threads (e.g. those of huggingface_hub's parallel
# downloads). Therefore, all bars are displayed in one display, which exists while
# there are bars to display. A stopped display can't be started again, because it
# would move the cursor up by the height it had, so a new one is created each time.
progress: Progress | None = None
progress_lock = threading.RLock()


@atexit.register
def stop_progress() -> None:
    # Bars that are still running when the program exits (e.g. after Ctrl+C
    # during a download) must not leave the terminal with a hidden cursor.
    global progress

    with progress_lock:
        if progress is not None:
            progress.stop()
            progress = None


# A class that provides the same interface as tqdm,
# but displays progress bars using Rich.
class TqdmShim(tqdm.tqdm):
    def __init__(self, *args: Any, **kwargs: Any):
        # The display that the bar is displayed in, and its task there.
        self.rich_progress: Progress | None = None
        self.rich_task_id = TaskID(0)

        kwargs["file"] = DiscardingFile(kwargs.get("file") or sys.stderr)

        # Chain up to the parent constructor to ensure that the internal state of the superclass
        # is correctly initialized, which some methods that we don't override might rely on.
        super().__init__(*args, **kwargs)

    def display(self, *args: Any, **kwargs: Any):
        global progress

        # Bars are displayed while they are incomplete, because some callers never
        # close their bars (e.g. huggingface_hub's snapshot downloads). Rich doesn't
        # display bars in output that isn't a terminal (e.g. a file), but it would
        # print an empty line each time a display stops.
        if (
            self.disable
            or (self.total and self.n >= self.total)
            or not rich.get_console().is_interactive
        ):
            self.remove_from_display()
            return

        # The text is formatted by tqdm, with a placeholder where tqdm's bar would be,
        # so that it shows the same information as tqdm would, in the same format.
        format_dict = self.format_dict
        bar_format = format_dict.pop("bar_format")
        total, n = format_dict["total"], format_dict["n"]
        if bar_format is None and total and n < total + 0.5 and total != float("inf"):
            # tqdm's default format when it displays a bar.
            bar_format = "{l_bar}{bar}{r_bar}"
        if bar_format is not None:
            bar_format = BAR_FIELD.sub(BAR, bar_format)
        before, bar, after = self.format_meter(
            **format_dict,
            bar_format=bar_format,
        ).partition(BAR)

        with progress_lock:
            if progress is None:
                progress = Progress(
                    TextColumn("{task.fields[before]}", markup=False),
                    OptionalBarColumn(),
                    TextColumn("{task.fields[after]}", markup=False),
                    # Bars are displayed when tqdm displays them, which it does
                    # at most every mininterval seconds.
                    auto_refresh=False,
                    transient=True,
                )
                progress.start()
            if self.rich_progress is not progress:
                self.rich_progress = progress
                self.rich_task_id = progress.add_task(
                    "", before="", bar=False, after=""
                )
            progress.update(
                self.rich_task_id,
                total=self.total or None,
                completed=self.n,
                # Rich's bar doesn't need the borders of tqdm's bar.
                before=before.rstrip().removesuffix("|").rstrip(),
                bar=bool(bar),
                after=after.lstrip().removeprefix("|").lstrip(),
                refresh=True,
            )

    def remove_from_display(self) -> None:
        global progress

        with progress_lock:
            if progress is not None and self.rich_progress is progress:
                progress.remove_task(self.rich_task_id)
                if progress.tasks:
                    progress.refresh()
                else:
                    progress.stop()
                    progress = None
            self.rich_progress = None

    def update(self, n: float | None = 1) -> bool | None:
        displayed = super().update(n)
        # tqdm displays bars at most every mininterval seconds, so it doesn't
        # necessarily display the update that completes a bar, which removes it.
        if self.rich_progress is not None and self.total and self.n >= self.total:
            self.display()
        return displayed

    def close(self):
        super().close()
        self.remove_from_display()

    def __del__(self):
        # tqdm closes bars that are garbage-collected, which acquires tqdm's lock.
        # But the garbage collector can run while progress_lock is held, and another
        # thread can hold tqdm's lock while it waits for progress_lock (in display()),
        # so collected bars are only removed from the display.
        self.remove_from_display()


def patch_tqdm():
    tqdm.tqdm = TqdmShim  # ty:ignore[invalid-assignment]
    tqdm.auto.tqdm = TqdmShim  # ty:ignore[invalid-assignment]
