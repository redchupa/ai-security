# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import sys
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import torch

from heretic.config import Settings
from heretic.model import Model, is_out_of_memory_error
from heretic.system import (
    CUDA_MEMORY_HEADROOM,
    cuda_may_use_system_memory,
    limit_cuda_memory,
)
from heretic.utils import Prompt, batchify

PROMPTS = [Prompt("system", f"prompt {index}") for index in range(10)]


def make_model(**settings: Any) -> Model:
    model = Model.__new__(Model)
    with patch.object(sys, "argv", ["heretic"]):
        model.settings = Settings(model="dummy", **settings)
    return model


class FakeInference:
    """Records the batches it gets, and runs out of memory for large batches."""

    def __init__(self, memory: int, error: Exception | None = None) -> None:
        self.memory = memory
        self.error = error or torch.OutOfMemoryError("CUDA out of memory.")
        self.batches: list[list[Prompt]] = []

    def __call__(self, batch: list[Prompt]) -> list[str]:
        self.batches.append(batch)
        if len(batch) > self.memory:
            raise self.error
        return [prompt.user.upper() for prompt in batch]


def flatten(batches: list[list[str]]) -> list[str]:
    return [result for batch in batches for result in batch]


class BatchSizeTests(unittest.TestCase):
    def setUp(self) -> None:
        printer = patch("heretic.model.print")
        self.print = printer.start()
        self.addCleanup(printer.stop)

    def test_fixed_batch_size_is_used_as_before(self) -> None:
        model = make_model(batch_size=4)
        inference = FakeInference(memory=100)

        results = model._run_batched("responses", PROMPTS, inference)

        self.assertEqual(inference.batches, batchify(PROMPTS, 4))
        self.assertEqual(flatten(results), [p.user.upper() for p in PROMPTS])
        # Nothing is recorded, because nothing is determined automatically.
        self.assertEqual(model.settings.batch_sizes, {})

    def test_fixed_batch_size_is_not_reduced(self) -> None:
        model = make_model(batch_size=4)
        inference = FakeInference(memory=2)

        with self.assertRaises(torch.OutOfMemoryError):
            model._run_batched("responses", PROMPTS, inference)

        self.assertEqual(len(inference.batches), 1)

    def test_automatic_batch_size_starts_with_max_batch_size(self) -> None:
        model = make_model(batch_size=0, max_batch_size=4)
        inference = FakeInference(memory=100)

        model._run_batched("logits", PROMPTS, inference)

        self.assertEqual(inference.batches, batchify(PROMPTS, 4))
        self.assertEqual(model.settings.batch_sizes, {"logits": 4})
        self.print.assert_not_called()

    def test_automatic_batch_size_is_halved_when_out_of_memory(self) -> None:
        model = make_model(batch_size=0, max_batch_size=8)
        inference = FakeInference(memory=3)

        results = model._run_batched("responses", PROMPTS, inference)

        # 8 and 4 prompts fail, then the rest is processed with batches of 2,
        # starting again with the first prompt that hasn't been processed.
        self.assertEqual(
            [len(batch) for batch in inference.batches],
            [8, 4, 2, 2, 2, 2, 2],
        )
        self.assertEqual(flatten(results), [p.user.upper() for p in PROMPTS])
        self.assertEqual(model.settings.batch_sizes, {"responses": 2})
        self.assertEqual(self.print.call_count, 2)

    def test_partial_batch_is_halved_from_its_actual_size(self) -> None:
        model = make_model(batch_size=0, max_batch_size=128)
        inference = FakeInference(memory=5)

        model._run_batched("residuals", PROMPTS, inference)

        # The first batch only has 10 prompts, so halving starts from 10, not 128.
        self.assertEqual(
            [len(batch) for batch in inference.batches],
            [10, 5, 5],
        )
        self.assertEqual(model.settings.batch_sizes, {"residuals": 5})

    def test_kinds_of_inference_have_separate_batch_sizes(self) -> None:
        model = make_model(batch_size=0, max_batch_size=8)

        model._run_batched("responses", PROMPTS, FakeInference(memory=2))
        model._run_batched("logits", PROMPTS, FakeInference(memory=100))

        self.assertEqual(
            model.settings.batch_sizes,
            {"responses": 2, "logits": 8},
        )

    def test_recorded_batch_size_is_used(self) -> None:
        # E.g. when continuing a run, or reproducing a model.
        model = make_model(batch_size=0, max_batch_size=128, batch_sizes={"logits": 3})
        inference = FakeInference(memory=100)

        model._run_batched("logits", PROMPTS, inference)

        self.assertEqual(inference.batches, batchify(PROMPTS, 3))

    def test_recorded_batch_sizes_are_serialized(self) -> None:
        model = make_model(batch_size=0, max_batch_size=8)
        model._run_batched("responses", PROMPTS, FakeInference(memory=4))

        restored = Settings.model_validate_init_only(
            model.settings.model_dump(),
            model.settings,
        )

        self.assertEqual(restored.batch_sizes, {"responses": 4})

    def test_out_of_memory_with_one_prompt_is_raised(self) -> None:
        model = make_model(batch_size=0, max_batch_size=4)

        with self.assertRaises(torch.OutOfMemoryError):
            model._run_batched("responses", PROMPTS, FakeInference(memory=0))

    def test_other_errors_are_raised(self) -> None:
        model = make_model(batch_size=0, max_batch_size=4)
        inference = FakeInference(memory=0, error=ValueError("bad prompt"))

        with self.assertRaisesRegex(ValueError, "bad prompt"):
            model._run_batched("responses", PROMPTS, inference)

        self.assertEqual(len(inference.batches), 1)
        self.assertEqual(model.settings.batch_sizes, {"responses": 4})


class OutOfMemoryErrorTests(unittest.TestCase):
    def test_recognizes_out_of_memory_errors(self) -> None:
        for error in [
            torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"),
            RuntimeError("MPS backend out of memory (MPS allocated: 17.00 GB)"),
            RuntimeError("XPU out of memory. Tried to allocate 1.00 GiB"),
            RuntimeError(
                "DefaultCPUAllocator: not enough memory: "
                "you tried to allocate 8589934592 bytes."
            ),
            RuntimeError(
                "[enforce fail at alloc_cpu.cpp:118] . DefaultCPUAllocator: "
                "can't allocate memory: you tried to allocate 8589934592 bytes."
            ),
        ]:
            with self.subTest(error=error):
                self.assertTrue(is_out_of_memory_error(error))

    def test_recognizes_wrapped_out_of_memory_errors(self) -> None:
        try:
            try:
                raise torch.OutOfMemoryError("CUDA out of memory.")
            except torch.OutOfMemoryError as error:
                raise ValueError("generation failed") from error
        except ValueError as error:
            self.assertTrue(is_out_of_memory_error(error))

    def test_ignores_other_errors(self) -> None:
        for error in [
            RuntimeError(
                "probability tensor contains either `inf`, `nan` or element < 0"
            ),
            ValueError("out of memory"),
            KeyError("memory"),
        ]:
            with self.subTest(error=error):
                self.assertFalse(is_out_of_memory_error(error))


GiB = 1024**3
CUDA0 = torch.device("cuda:0")
CUDA1 = torch.device("cuda:1")


class CudaMemoryLimitTests(unittest.TestCase):
    def limit(self, free: int, total: int, held: int) -> tuple[dict, MagicMock]:
        with (
            patch("torch.cuda.mem_get_info", return_value=(free, total)),
            patch("torch.cuda.memory_reserved", return_value=held),
            patch("torch.cuda.set_per_process_memory_fraction") as set_fraction,
        ):
            limits = limit_cuda_memory([CUDA0])
        return limits, set_fraction

    def test_limit_is_held_and_free_memory_minus_headroom(self) -> None:
        limits, set_fraction = self.limit(free=10 * GiB, total=16 * GiB, held=2 * GiB)

        limit = 12 * GiB - CUDA_MEMORY_HEADROOM
        self.assertEqual(limits, {CUDA0: limit})
        set_fraction.assert_called_once_with(limit / (16 * GiB), CUDA0)

    def test_without_free_memory_the_limit_is_what_is_held(self) -> None:
        limits, set_fraction = self.limit(
            free=CUDA_MEMORY_HEADROOM // 2, total=16 * GiB, held=2 * GiB
        )

        self.assertEqual(limits, {CUDA0: 2 * GiB})
        set_fraction.assert_called_once_with(2 / 16, CUDA0)

    def test_fraction_is_at_most_one(self) -> None:
        _, set_fraction = self.limit(free=16 * GiB, total=16 * GiB, held=GiB)

        set_fraction.assert_called_once_with(1.0, CUDA0)

    def test_only_nvidia_cuda_on_windows_may_use_system_memory(self) -> None:
        for platform, cuda_available, hip, expected in [
            ("win32", True, None, True),
            ("linux", True, None, False),
            ("win32", False, None, False),
            # ROCm builds of PyTorch use the CUDA API too.
            ("win32", True, "6.4", False),
        ]:
            with (
                self.subTest(platform=platform, cuda_available=cuda_available, hip=hip),
                patch.object(sys, "platform", platform),
                patch("torch.cuda.is_available", return_value=cuda_available),
                patch.object(torch.version, "hip", hip),
            ):
                self.assertEqual(cuda_may_use_system_memory(), expected)


class ModelMemoryLimitTests(unittest.TestCase):
    def setUp(self) -> None:
        printer = patch("heretic.model.print")
        self.print = printer.start()
        self.addCleanup(printer.stop)

    def make_model(self, **settings: Any) -> Model:
        model = make_model(**settings)
        parameters = [
            SimpleNamespace(device=torch.device(device))
            for device in ["cuda:1", "cpu", "cuda:0", "cuda:0"]
        ]
        model.model = cast(Any, SimpleNamespace(parameters=lambda: parameters))
        return model

    def test_automatic_batch_sizes_limit_the_devices_of_the_model(self) -> None:
        model = self.make_model(batch_size=0)

        with (
            patch("heretic.model.cuda_may_use_system_memory", return_value=True),
            patch(
                "heretic.model.limit_cuda_memory",
                return_value={CUDA0: GiB, CUDA1: 2 * GiB},
            ) as limit,
        ):
            model._limit_memory_for_automatic_batch_sizes()

        limit.assert_called_once_with([CUDA0, CUDA1])
        self.assertEqual(self.print.call_count, 2)

    def test_fixed_batch_size_is_not_limited(self) -> None:
        model = self.make_model(batch_size=4)

        with (
            patch("heretic.model.cuda_may_use_system_memory", return_value=True),
            patch("heretic.model.limit_cuda_memory") as limit,
        ):
            model._limit_memory_for_automatic_batch_sizes()

        limit.assert_not_called()

    def test_nothing_is_limited_where_running_out_of_memory_fails(self) -> None:
        model = self.make_model(batch_size=0)

        with (
            patch("heretic.model.cuda_may_use_system_memory", return_value=False),
            patch("heretic.model.limit_cuda_memory") as limit,
        ):
            model._limit_memory_for_automatic_batch_sizes()

        limit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
