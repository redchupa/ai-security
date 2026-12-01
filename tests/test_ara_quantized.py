# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# With quantization = "bnb_4bit", the base weights of the modules that ARA modifies
# are bitsandbytes Params4bit tensors, which store packed 4-bit values as uint8.
# ARA must dequantize them before using them in floating point operations; using
# the raw tensor crashed with "linalg.vector_norm: Expected a floating point or
# complex tensor as input. Got Byte" (p-e-w/heretic#365, p-e-w/heretic#410).

import math
import unittest
from types import SimpleNamespace
from typing import Any, cast

import bitsandbytes as bnb
import bitsandbytes.functional as BNB_F
import torch
from peft import LoraConfig, get_peft_model
from torch import Tensor
from torch.nn import Module

from heretic.modifiers.ara import ARA, Parameters
from heretic.modifiers.ara import Settings as ARASettings

INPUT_SIZE = 64
OUTPUT_SIZE = 32
PROMPT_COUNT = 8
LORA_RANK = 4


class _Wrapper(Module):
    def __init__(self, layer: Module) -> None:
        super().__init__()
        self.proj = layer


class _Model:
    def __init__(self, module: Module) -> None:
        self.module = module

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        return {"mlp.down_proj": [self.module]}


def _with_lora(layer: Module) -> Module:
    # Wrap the layer the same way Model.apply_lora does, so that PEFT picks
    # its bitsandbytes LoRA layer for quantized layers.
    peft_model = get_peft_model(
        _Wrapper(layer),
        LoraConfig(
            r=LORA_RANK,
            lora_alpha=LORA_RANK,
            target_modules=["proj"],
            lora_dropout=0,
            bias="none",
        ),
    )
    return cast(Module, cast(Any, peft_model).base_model.model.proj)


def _run_ara(module: Module, inputs: Tensor, outputs: Tensor) -> tuple[Tensor, Tensor]:
    ara = ARA(
        heretic_settings=cast(Any, SimpleNamespace(seed=12345)),
        settings=ARASettings(lora_rank=LORA_RANK),
    )
    good_inputs, bad_inputs = inputs[:PROMPT_COUNT], inputs[PROMPT_COUNT:]
    good_outputs, bad_outputs = outputs[:PROMPT_COUNT], outputs[PROMPT_COUNT:]
    ara.good_module_io = [{"mlp.down_proj": {0: (good_inputs, good_outputs)}}]
    ara.bad_module_io = [{"mlp.down_proj": {0: (bad_inputs, bad_outputs)}}]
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

    lora_A = cast(Tensor, cast(Any, module).lora_A["default"].weight).detach()
    lora_B = cast(Tensor, cast(Any, module).lora_B["default"].weight).detach()
    return lora_A, lora_B


class ARAQuantizedTests(unittest.TestCase):
    def test_modifies_4bit_layer_like_its_dequantized_weights(self) -> None:
        generator = torch.Generator().manual_seed(0)
        weight = torch.randn(OUTPUT_SIZE, INPUT_SIZE, generator=generator) / math.sqrt(
            INPUT_SIZE
        )
        inputs = torch.randn(2 * PROMPT_COUNT, INPUT_SIZE, generator=generator)
        inputs[PROMPT_COUNT:] += 2.0 * torch.randn(1, INPUT_SIZE, generator=generator)

        quantized_layer = bnb.nn.Linear4bit(
            INPUT_SIZE,
            OUTPUT_SIZE,
            bias=False,
            compute_dtype=torch.float32,
            quant_type="nf4",
        )
        # Params4bit takes its arguments in __new__, which the type checker misses.
        quantized_layer.weight = cast(Any, bnb.nn.Params4bit)(
            weight,
            requires_grad=False,
            quant_type="nf4",
        )
        # Moving the layer to a device quantizes its weight.
        quantized_layer = quantized_layer.to("cpu")
        quantized_weight = cast(Any, quantized_layer.weight)
        self.assertEqual(quantized_weight.dtype, torch.uint8)

        dequantized_weight = BNB_F.dequantize_4bit(
            quantized_weight.data,
            quantized_weight.quant_state,
        ).to(torch.float32)
        float_layer = torch.nn.Linear(INPUT_SIZE, OUTPUT_SIZE, bias=False)
        with torch.no_grad():
            float_layer.weight.copy_(dequantized_weight)

        outputs = inputs @ dequantized_weight.T

        quantized_A, quantized_B = _run_ara(
            _with_lora(quantized_layer),
            inputs,
            outputs,
        )
        float_A, float_B = _run_ara(_with_lora(float_layer), inputs, outputs)

        # The optimization actually changed the adapter.
        self.assertGreater(torch.linalg.matrix_norm(quantized_B).item(), 0)
        # ARA sees the quantized layer as the dequantized weights it represents.
        self.assertTrue(torch.equal(quantized_A, float_A))
        self.assertTrue(torch.equal(quantized_B, float_B))


if __name__ == "__main__":
    unittest.main()
