# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Reproduces p-e-w/heretic#522: ARA changes a weight matrix in directions in which
# none of the observed module inputs (the good and bad prompts) have a component.
# The loss cannot see those changes, but they change the module's output for any
# other input that has a component in those directions.
#
# With LoRA, the weight change is B @ A. A starts as a random matrix, so most of
# it lies outside the span of the observed inputs, and its gradient lies inside
# that span, so that part of A is never corrected. As B grows to fit the observed
# inputs, B @ A changes the operator outside the span as a side effect. With row
# normalization (the default), the loss also depends on the row norms of the whole
# matrix, which the optimizer can change through the unobserved directions.
#
# The tests marked as expected failures describe the desired behavior. They will
# report an unexpected success once ARA keeps its changes inside the observed span,
# and should then become regular tests.

import math
import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch
import torch.linalg as LA
from peft import LoraConfig
from peft.tuners.lora.layer import Linear
from torch import Tensor

from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as ARASettings

INPUT_SIZE = 64
OUTPUT_SIZE = 32
# Per prompt set, so the observed inputs span at most 16 of the 64 input dimensions.
PROMPT_COUNT = 8
LORA_RANK = 8


class _Model:
    def __init__(self, module: Linear) -> None:
        self.module = module

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Linear]]:
        return {"mlp.down_proj": [self.module]}


def _run_ara(preserve_row_magnitudes: bool) -> tuple[Tensor, Tensor]:
    """
    Run ARA on a single random linear module and return the observed inputs
    (good and bad) and the resulting weight change B @ A.
    """
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(OUTPUT_SIZE, INPUT_SIZE, generator=generator) / math.sqrt(
        INPUT_SIZE
    )
    good_inputs = torch.randn(PROMPT_COUNT, INPUT_SIZE, generator=generator)
    # The bad inputs share an offset, which plays the role of a refusal direction.
    bad_inputs = torch.randn(
        PROMPT_COUNT, INPUT_SIZE, generator=generator
    ) + 2.0 * torch.randn(1, INPUT_SIZE, generator=generator)

    base_layer = torch.nn.Linear(INPUT_SIZE, OUTPUT_SIZE, bias=False)
    with torch.no_grad():
        base_layer.weight.copy_(weight)
    base_layer.weight.requires_grad_(False)
    module = Linear(
        base_layer,
        "default",
        config=LoraConfig(r=LORA_RANK, lora_alpha=LORA_RANK),
        r=LORA_RANK,
        lora_alpha=LORA_RANK,
    )

    ara = ARA(
        heretic_settings=cast(Any, SimpleNamespace(seed=12345)),
        settings=ARASettings(
            lora_rank=LORA_RANK,
            preserve_row_magnitudes=preserve_row_magnitudes,
        ),
    )
    ara.good_module_io = [{"mlp.down_proj": {0: (good_inputs, good_inputs @ weight.T)}}]
    ara.bad_module_io = [{"mlp.down_proj": {0: (bad_inputs, bad_inputs @ weight.T)}}]
    parameters = Parameters(
        start_layer_index=0,
        end_layer_index=1,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.5,
        overcorrect_relative_weight=0.5,
        neighbor_count=3,
    )
    ctx = SimpleNamespace(get_model=lambda: _Model(module))

    # Heretic runs with gradients disabled globally. The L-BFGS optimizer
    # enables them for its closure.
    with torch.no_grad():
        ara.modify_model(cast(Any, ctx), parameters)

    lora_A = cast(Tensor, module.lora_A["default"].weight).detach()
    lora_B = cast(Tensor, module.lora_B["default"].weight).detach()
    return torch.cat([good_inputs, bad_inputs]), lora_B @ lora_A


def _split_weight_change(inputs: Tensor, weight_change: Tensor) -> tuple[float, float]:
    """
    Return the Frobenius norms of the parts of the weight change that act inside
    and outside the span of the inputs.
    """
    basis, _ = LA.qr(inputs.T)
    projection = basis @ basis.T
    inside = LA.matrix_norm(weight_change @ projection).item()
    outside = LA.matrix_norm(
        weight_change @ (torch.eye(inputs.shape[1]) - projection)
    ).item()
    return inside, outside


class ARAUnobservedSubspaceTests(unittest.TestCase):
    def test_changes_the_weights_for_the_observed_inputs(self) -> None:
        # Guards the setup used below: ARA must actually change the module.
        for preserve_row_magnitudes in (False, True):
            inputs, weight_change = _run_ara(preserve_row_magnitudes)
            inside, _ = _split_weight_change(inputs, weight_change)
            self.assertGreater(inside, 0.1)

    @unittest.expectedFailure
    def test_keeps_weight_change_inside_the_observed_span(self) -> None:
        inputs, weight_change = _run_ara(preserve_row_magnitudes=False)
        inside, outside = _split_weight_change(inputs, weight_change)
        self.assertLess(outside, 1e-3 * inside)

    @unittest.expectedFailure
    def test_keeps_weight_change_inside_the_observed_span_with_row_normalization(
        self,
    ) -> None:
        inputs, weight_change = _run_ara(preserve_row_magnitudes=True)
        inside, outside = _split_weight_change(inputs, weight_change)
        self.assertLess(outside, 1e-3 * inside)


if __name__ == "__main__":
    unittest.main()
