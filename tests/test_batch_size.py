# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import sys
import unittest
from typing import Any
from unittest.mock import patch

import torch

from heretic.config import Settings
from heretic.model import Model, is_out_of_memory_error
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


if __name__ == "__main__":
    unittest.main()
