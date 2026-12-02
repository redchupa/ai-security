# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import re
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import LoraLayer
from transformers import (
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    PreTrainedModel,
    Qwen3NextConfig,
    Qwen3NextForCausalLM,
)

from heretic.config import QuantizationMethod, default_layer_module_targets
from heretic.model import Model


def _model(transformers_model: PreTrainedModel) -> Model:
    model = Model.__new__(Model)
    model.settings = cast(
        Any,
        SimpleNamespace(
            model="",
            quantization=QuantizationMethod.NONE,
            layer_module_targets=default_layer_module_targets(),
        ),
    )
    model.model = transformers_model
    model.needs_reload = False
    return model


class LoraTargetTests(unittest.TestCase):
    """
    Every module that Heretic modifies needs a LoRA adapter. PEFT rewrites the
    targets of MoE models whose experts Transformers 5 fused, which dropped dense
    and shared-expert projections before PEFT 0.22.
    """

    def _check_all_modules_have_adapters(
        self,
        transformers_model: PreTrainedModel,
        expected_modules: list[str],
    ) -> None:
        model = _model(transformers_model)

        model.apply_lora(2)

        modules = [
            name
            for layer_index in range(len(model.get_layers()))
            for modules in model.get_layer_modules(layer_index).values()
            for module in modules
            for name, candidate in model.get_layers()[layer_index].named_modules()
            if candidate is module
        ]
        self.assertEqual(modules, expected_modules)
        for layer_index in range(len(model.get_layers())):
            for modules in model.get_layer_modules(layer_index).values():
                for module in modules:
                    self.assertIsInstance(module, LoraLayer)

    def test_qwen3_next(self) -> None:
        torch.manual_seed(0)
        config = Qwen3NextConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            linear_num_value_heads=2,
            linear_num_key_heads=1,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
        )

        self._check_all_modules_have_adapters(
            Qwen3NextForCausalLM(config),
            # The routed experts are fused into one parameter, which isn't a module.
            [
                "linear_attn.out_proj",
                "mlp.shared_expert.down_proj",
                "linear_attn.out_proj",
                "mlp.shared_expert.down_proj",
                "linear_attn.out_proj",
                "mlp.shared_expert.down_proj",
                "self_attn.o_proj",
                "mlp.shared_expert.down_proj",
            ],
        )

    def test_deepseek_v3(self) -> None:
        torch.manual_seed(0)
        config = DeepseekV3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=8,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            first_k_dense_replace=1,
            n_group=1,
            topk_group=1,
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_rope_head_dim=4,
            qk_nope_head_dim=4,
            v_head_dim=4,
        )

        self._check_all_modules_have_adapters(
            DeepseekV3ForCausalLM(config),
            [
                "self_attn.o_proj",
                "mlp.down_proj",
                "self_attn.o_proj",
                "mlp.shared_experts.down_proj",
            ],
        )

    def test_llama(self) -> None:
        # Not affected, as a control.
        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )

        self._check_all_modules_have_adapters(
            LlamaForCausalLM(config),
            [
                "self_attn.o_proj",
                "mlp.down_proj",
                "self_attn.o_proj",
                "mlp.down_proj",
            ],
        )

    def test_dropped_target_raises(self) -> None:
        # PEFT rewrites the targets in place, so a target it drops is also gone
        # from the configuration afterwards. Simulate that for one module.
        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        model = _model(LlamaForCausalLM(config))
        dropped = "model.layers.1.mlp.down_proj"

        def get_peft_model_dropping_target(
            transformers_model: PreTrainedModel,
            peft_config: LoraConfig,
        ) -> Any:
            peft_config.target_modules = [
                name for name in peft_config.target_modules or [] if name != dropped
            ]
            return get_peft_model(transformers_model, peft_config)

        with patch("heretic.model.get_peft_model", get_peft_model_dropping_target):
            with self.assertRaisesRegex(Exception, re.escape(dropped)):
                model.apply_lora(2)


if __name__ == "__main__":
    unittest.main()
