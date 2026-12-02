# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch
from peft import PeftModel
from peft.tuners.lora import LoraLayer
from safetensors.torch import load_file
from torch import Tensor
from transformers import LlamaConfig, LlamaForCausalLM

from heretic.config import QuantizationMethod, default_layer_module_targets
from heretic.model import Model


def _lora_layers(model: Model) -> dict[str, LoraLayer]:
    return {
        name: module
        for name, module in model.model.named_modules()
        if isinstance(module, LoraLayer)
    }


def _base_weight(module: LoraLayer) -> Tensor:
    return cast(Tensor, module.get_base_layer().weight)


def _adapter_weights(module: LoraLayer) -> list[Tensor]:
    return [
        cast(Tensor, adapters["default"].weight)
        for adapters in (module.lora_A, module.lora_B)
    ]


def _base_weights(model: Model) -> dict[str, Tensor]:
    return {
        name: _base_weight(module).detach().clone()
        for name, module in _lora_layers(model).items()
    }


class MergedWeightsTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        model = Model.__new__(Model)
        model.settings = cast(
            Any,
            SimpleNamespace(
                model="",
                quantization=QuantizationMethod.NONE,
                layer_module_targets=default_layer_module_targets(),
            ),
        )
        model.model = cast(Any, LlamaForCausalLM(config)).to(torch.bfloat16)
        model.needs_reload = False
        model.original_weights = {}
        model.apply_lora(4)
        self.model = model
        self.original = _base_weights(model)
        self.input_ids = torch.randint(0, config.vocab_size, (2, 7))

    def _set_adapters(self, seed: int, names: list[str] | None = None) -> None:
        # Small random adapters, like those of a modification that changes the
        # weights by much less than their magnitude.
        generator = torch.Generator().manual_seed(seed)
        for name, module in _lora_layers(self.model).items():
            if names is not None and name not in names:
                continue
            for weight in _adapter_weights(module):
                with torch.no_grad():
                    weight.copy_(
                        torch.randn(weight.shape, generator=generator) * 0.05,
                    )

    def _logits(self, model: Any) -> Tensor:
        with torch.no_grad():
            return model(input_ids=self.input_ids).logits

    def _exported(self) -> Any:
        # What exporting the merged model does on master.
        return cast(PeftModel, copy.deepcopy(self.model.model)).merge_and_unload()

    def test_merged_model_computes_like_exported_model(self) -> None:
        self._set_adapters(seed=1)
        exported = self._exported()
        unmerged_logits = self._logits(self.model.model)

        self.model.merge_lora()

        merged_logits = self._logits(self.model.model)
        self.assertTrue(torch.equal(merged_logits, self._logits(exported)))
        # The reason for merging: unmerged adapters compute something else.
        self.assertFalse(torch.equal(unmerged_logits, merged_logits))

    def test_reset_restores_original_weights_exactly(self) -> None:
        self._set_adapters(seed=1)
        self.model.merge_lora()

        self.assertTrue(self.model.reset_model())

        for name, module in _lora_layers(self.model).items():
            self.assertFalse(module.merged)
            self.assertTrue(torch.equal(_base_weight(module), self.original[name]))
            for weight in _adapter_weights(module):
                self.assertFalse(weight.any())

    def test_next_modification_starts_from_original_weights(self) -> None:
        self._set_adapters(seed=1)
        self.model.merge_lora()
        self.model.reset_model()
        self._set_adapters(seed=2)
        exported = self._exported()

        self.model.merge_lora()

        self.assertTrue(
            torch.equal(self._logits(self.model.model), self._logits(exported))
        )

    def test_only_modified_modules_are_merged_and_copied(self) -> None:
        name = next(iter(_lora_layers(self.model)))
        self._set_adapters(seed=1, names=[name])

        self.model.merge_lora()

        self.assertEqual(list(self.model.original_weights), [name])
        for other_name, module in _lora_layers(self.model).items():
            self.assertEqual(module.merged, other_name == name)
            if other_name != name:
                self.assertTrue(
                    torch.equal(_base_weight(module), self.original[other_name])
                )

    def test_merging_again_changes_nothing(self) -> None:
        self._set_adapters(seed=1)
        self.model.merge_lora()
        merged = _base_weights(self.model)

        self.model.merge_lora()

        for name, weight in _base_weights(self.model).items():
            self.assertTrue(torch.equal(weight, merged[name]))

    def test_exported_model_has_the_evaluated_weights(self) -> None:
        self._set_adapters(seed=1)
        exported = self._exported()
        self.model.merge_lora()
        evaluated_logits = self._logits(self.model.model)

        merged_model = self.model.get_merged_model()

        self.assertTrue(self.model.needs_reload)
        self.assertEqual(merged_model.state_dict().keys(), exported.state_dict().keys())
        for name, tensor in merged_model.state_dict().items():
            self.assertTrue(torch.equal(tensor, exported.state_dict()[name]), name)
        self.assertTrue(torch.equal(self._logits(merged_model), evaluated_logits))

    def test_saved_adapter_is_not_affected_by_merging(self) -> None:
        self._set_adapters(seed=1)
        with tempfile.TemporaryDirectory() as unmerged_directory:
            self.model.model.save_pretrained(unmerged_directory)
            unmerged = load_file(Path(unmerged_directory) / "adapter_model.safetensors")
        self.model.merge_lora()

        with tempfile.TemporaryDirectory() as merged_directory:
            self.model.model.save_pretrained(merged_directory)
            merged = load_file(Path(merged_directory) / "adapter_model.safetensors")

        self.assertEqual(merged.keys(), unmerged.keys())
        for name, tensor in merged.items():
            self.assertTrue(torch.equal(tensor, unmerged[name]), name)

    def test_quantized_models_keep_unmerged_adapters(self) -> None:
        self.model.settings.quantization = QuantizationMethod.BNB_4BIT
        self._set_adapters(seed=1)

        self.model.merge_lora()

        self.assertFalse(
            any(module.merged for module in _lora_layers(self.model).values())
        )
        self.assertEqual(self.model.original_weights, {})


if __name__ == "__main__":
    unittest.main()
