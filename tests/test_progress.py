# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import gc
import io
import threading
import time
import unittest
from typing import Any

import pyte
import rich
from pyte.modes import LNM

from heretic import progress
from heretic.progress import TqdmShim

WIDTH = 100
HEIGHT = 20

# The format of huggingface_hub's "Downloading bytes" bar, whose postfix is a speed.
XET_TRANSFER_BAR_FORMAT = "{desc}: {bar}| {n_fmt:>5}B{postfix:>12}"


def make_bar(**kwargs: Any) -> TqdmShim:
    # Unless a test says otherwise, tqdm displays every update.
    return TqdmShim(**{"mininterval": 0, "miniters": 1, **kwargs})


class ProgressTests(unittest.TestCase):
    """
    The bars are displayed by Rich's global console, which Heretic also prints
    with. Here, it writes to a virtual terminal, whose screen the tests check.
    """

    def setUp(self) -> None:
        self.output = io.StringIO()
        self.console_state = rich.get_console().__dict__.copy()
        rich.reconfigure(
            file=self.output,
            force_terminal=True,
            legacy_windows=False,
            color_system=None,
            width=WIDTH,
            height=HEIGHT,
        )

    def tearDown(self) -> None:
        progress.stop_progress()
        rich.get_console().__dict__ = self.console_state

    def terminal(self) -> pyte.Screen:
        screen = pyte.Screen(WIDTH, HEIGHT)
        # Terminals start a new line at the left, which pyte doesn't by default.
        screen.set_mode(LNM)
        pyte.Stream(screen).feed(self.output.getvalue())
        return screen

    def screen(self) -> list[str]:
        # Rich's live display redraws the bars in place,
        # so the screen shows what the user sees.
        return [line.rstrip() for line in self.terminal().display if line.strip()]

    def cursor_hidden(self) -> bool:
        return self.terminal().cursor.hidden

    def test_bars_stay_displayed_when_another_bar_is_closed(self) -> None:
        # Bars can exist at the same time, e.g. in huggingface_hub's parallel
        # downloads, and the first one isn't necessarily closed last.
        first = make_bar(total=10, desc="first")
        second = make_bar(total=10, desc="second")
        first.update(3)
        second.update(5)

        screen = self.screen()
        self.assertEqual(len(screen), 2, screen)
        self.assertTrue(screen[0].startswith("first"), screen)
        self.assertTrue(screen[1].startswith("second"), screen)

        first.close()
        second.update(2)

        screen = self.screen()
        self.assertEqual(len(screen), 1, screen)
        self.assertTrue(screen[0].startswith("second:  70%"), screen)

        second.close()

    def test_bars_can_be_used_from_several_threads(self) -> None:
        def count() -> None:
            with make_bar(total=50) as bar:
                for _ in range(50):
                    bar.update(1)

        threads = [threading.Thread(target=count) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(self.screen(), [])

    def test_printed_text_stays_and_closed_bars_disappear(self) -> None:
        first = make_bar(total=10, desc="first")
        rich.print("printed while a bar is displayed")
        second = make_bar(total=10, desc="second")
        first.close()
        rich.print("printed after the first bar was closed")
        second.close()
        rich.print("printed after all bars were closed")

        self.assertEqual(
            self.screen(),
            [
                "printed while a bar is displayed",
                "printed after the first bar was closed",
                "printed after all bars were closed",
            ],
        )

    def test_statistics_are_formatted_by_tqdm(self) -> None:
        bar = make_bar(
            desc="Downloading bytes",
            total=2000,
            unit="B",
            unit_scale=True,
            bar_format=XET_TRANSFER_BAR_FORMAT,
        )
        bar.set_postfix_str("5.0MB/s", refresh=False)
        bar.update(1000)

        # As tqdm would show it ("Downloading bytes: <bar>|  1.00kB   , 5.0MB/s"),
        # with Rich's bar in place of tqdm's.
        (line,) = self.screen()
        self.assertTrue(line.startswith("Downloading bytes:"), line)
        self.assertTrue(line.endswith("1.00kB   , 5.0MB/s"), line)
        self.assertEqual(line.count("B/s"), 1, line)
        self.assertNotIn("|", line)

        bar.close()

    def test_bars_without_a_total_have_no_bar_like_in_tqdm(self) -> None:
        bar = make_bar(desc="counting")
        bar.update(7)

        (line,) = self.screen()
        self.assertTrue(line.startswith("counting: 7it ["), line)

        bar.close()

    def test_completed_bars_disappear_even_if_not_closed(self) -> None:
        # huggingface_hub completes its download bars without closing them,
        # and tqdm doesn't display every update.
        bar = TqdmShim(total=4, desc="downloading", mininterval=3600)
        time.sleep(0.01)
        bar.update(4)

        self.assertEqual(self.screen(), [])

    def test_abandoned_bars_disappear_when_they_are_collected(self) -> None:
        # lm-eval abandons its bar when a batch size runs out of memory,
        # and accelerate collects the garbage before trying a smaller one.
        def run_batch() -> None:
            bar = make_bar(total=10, desc="abandoned")
            bar.update(3)
            raise RuntimeError("out of memory")

        try:
            run_batch()
        except RuntimeError:
            pass
        gc.collect()

        self.assertEqual(self.screen(), [])

    def test_collecting_a_bar_doesnt_wait_for_tqdms_lock(self) -> None:
        # The garbage collector can collect a bar in a thread that holds the lock of
        # the display, while another thread holds tqdm's lock and waits for the lock
        # of the display (tqdm calls display() with its lock held).
        bar = make_bar(total=10, desc="collected")
        bar.update(3)

        def collect() -> None:
            with progress.progress_lock:
                bar.__del__()

        collector = threading.Thread(target=collect)
        with TqdmShim.get_lock():
            collector.start()
            collector.join(timeout=5)
            waiting_for_tqdms_lock = collector.is_alive()
        collector.join()

        self.assertFalse(waiting_for_tqdms_lock)
        self.assertEqual(self.screen(), [])

    def test_cursor_is_shown_when_exiting_with_bars_displayed(self) -> None:
        # E.g. after Ctrl+C during a download.
        bar = make_bar(total=10, desc="interrupted")
        bar.update(3)
        self.assertTrue(self.cursor_hidden())

        progress.stop_progress()  # Registered to run at exit.

        self.assertFalse(self.cursor_hidden())
        self.assertEqual(self.screen(), [])

    def test_nothing_is_written_if_the_output_is_not_a_terminal(self) -> None:
        rich.reconfigure(file=self.output, force_terminal=False)

        bar = make_bar(total=10, desc="piped")
        bar.update(3)
        bar.close()

        self.assertEqual(self.output.getvalue(), "")

    def test_disabled_bars_are_not_displayed(self) -> None:
        bar = TqdmShim(total=4, desc="disabled", disable=True)
        bar.update(2)
        bar.close()

        self.assertEqual(self.output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
