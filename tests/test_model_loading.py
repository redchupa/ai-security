# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, HYV3Config, HYV3ForCausalLM

from heretic.config import QuantizationMethod
from heretic.model import Model, get_fp8_loading_kwargs


def make_model_for_loading_test(dtypes: list[str]) -> Model:
    model = Model.__new__(Model)
    model.settings = cast(
        Any,
        SimpleNamespace(
            dtypes=dtypes,
            model="test-model",
            quantization=QuantizationMethod.NONE,
            device_map=None,
            system_prompt="",
        ),
    )
    model.max_memory = None
    model.revision_kwargs = {}
    model.trusted_models = set()
    model.fp8_quantization_config = None
    model.model = None
    model._get_quantization_config = Mock(return_value=None)
    model.generate = Mock()
    return model


class ModelLoadingTests(unittest.TestCase):
    def test_reports_each_dtype_failure_and_clears_cache(self) -> None:
        model = make_model_for_loading_test(["auto", "float16"])
        model_class = Mock()
        model_class.from_pretrained.side_effect = [
            ValueError("auto is unsupported"),
            RuntimeError("float16 ran out of memory"),
        ]

        with (
            patch("heretic.model.get_model_class", return_value=model_class),
            patch("heretic.model.empty_cache") as empty_cache,
        ):
            with self.assertRaises(Exception) as raised:
                model._load_model_with_dtype_fallback()

        message = str(raised.exception)
        self.assertIn("auto: auto is unsupported", message)
        self.assertIn("float16: float16 ran out of memory", message)
        self.assertEqual(empty_cache.call_count, 2)
        self.assertIsNone(model.model)

    def test_continues_to_next_dtype_after_failure(self) -> None:
        model = make_model_for_loading_test(["auto", "float16"])
        model_class = Mock()
        loaded_model = SimpleNamespace(dtype=torch.float16)
        model_class.from_pretrained.side_effect = [
            # Errors about something being unsupported can be caused by the dtype
            # (e.g. bfloat16 on older GPUs), so the fallback must go on.
            ValueError("auto is unsupported"),
            loaded_model,
        ]

        with (
            patch("heretic.model.get_model_class", return_value=model_class),
            patch("heretic.model.empty_cache") as empty_cache,
        ):
            model._load_model_with_dtype_fallback()

        self.assertIs(model.model, loaded_model)
        self.assertEqual(model.dtype, torch.float16)
        self.assertEqual(empty_cache.call_count, 1)
        self.assertEqual(
            [
                call.kwargs["dtype"]
                for call in model_class.from_pretrained.call_args_list
            ],
            ["auto", "float16"],
        )

    def test_continues_after_failed_test_generation(self) -> None:
        model = make_model_for_loading_test(["auto", "float32"])
        model_class = Mock()
        model_class.from_pretrained.side_effect = [
            SimpleNamespace(dtype=torch.bfloat16),
            SimpleNamespace(dtype=torch.float32),
        ]
        model.generate = Mock(
            side_effect=[
                RuntimeError(
                    "probability tensor contains either `inf`, `nan` or element < 0"
                ),
                None,
            ]
        )

        with (
            patch("heretic.model.get_model_class", return_value=model_class),
            patch("heretic.model.empty_cache"),
        ):
            model._load_model_with_dtype_fallback()

        self.assertEqual(model.dtype, torch.float32)

    def test_stops_after_error_that_does_not_depend_on_dtype(self) -> None:
        for error in [
            TypeError(
                "NemotronHForCausalLM.__init__() got an unexpected keyword argument 'dtype'"
            ),
            ValueError(
                "Unrecognized configuration class <class 'LlavaConfig'> "
                "for this kind of AutoModel: AutoModelForCausalLM."
            ),
            ValueError(
                "The checkpoint you are trying to load has model type `foo` "
                "but Transformers does not recognize this architecture."
            ),
            ValueError(
                "The repository org/model contains custom code which must be executed "
                "to correctly load the model. Please pass the argument "
                "`trust_remote_code=True` to allow custom code to be run."
            ),
            ModuleNotFoundError("No module named 'mamba_ssm'"),
        ]:
            with self.subTest(error=error):
                model = make_model_for_loading_test(
                    ["auto", "float16", "bfloat16", "float32"]
                )
                model_class = Mock()
                model_class.from_pretrained.side_effect = error

                with (
                    patch("heretic.model.get_model_class", return_value=model_class),
                    patch("heretic.model.empty_cache"),
                ):
                    with self.assertRaises(Exception) as raised:
                        model._load_model_with_dtype_fallback()

                self.assertEqual(model_class.from_pretrained.call_count, 1)
                self.assertIn(f"auto: {error}", str(raised.exception))


def loaded_model_from(module: str) -> Any:
    # A loaded model whose class is defined in the given module.
    model_class = type(
        "NemotronHForCausalLM",
        (),
        {"__module__": module, "dtype": torch.bfloat16},
    )
    return model_class()


class RemoteCodeTests(unittest.TestCase):
    def load(self, model: Model, loaded_model: Any) -> Mock:
        model_class = Mock()
        model_class.from_pretrained.return_value = loaded_model
        with (
            patch("heretic.model.get_model_class", return_value=model_class),
            patch("heretic.model.empty_cache"),
        ):
            model._load_model_with_dtype_fallback()
        return model_class

    def test_model_implemented_by_transformers_is_reloaded_without_remote_code(
        self,
    ) -> None:
        # E.g. NemotronH, whose repository also has code that needs mamba-ssm.
        model = make_model_for_loading_test(["auto"])
        loaded_model = loaded_model_from(
            "transformers.models.nemotron_h.modeling_nemotron_h"
        )

        self.load(model, loaded_model)
        model_class = self.load(model, loaded_model)

        self.assertEqual(model.trusted_models, set())
        self.assertIsNone(
            model_class.from_pretrained.call_args.kwargs["trust_remote_code"]
        )

    def test_model_with_remote_code_is_reloaded_without_asking_again(self) -> None:
        model = make_model_for_loading_test(["auto"])
        loaded_model = loaded_model_from(
            "transformers_modules.vendor.model.modeling_model"
        )

        self.load(model, loaded_model)
        model_class = self.load(model, loaded_model)

        self.assertEqual(model.trusted_models, {"test-model"})
        self.assertTrue(
            model_class.from_pretrained.call_args.kwargs["trust_remote_code"]
        )


FP8 = torch.float8_e4m3fn

# The weights that tencent/Hy3-FP8 stores in FP8, each with one scale.
HY3_FP8_WEIGHT = re.compile(
    r"model\.layers\.\d+\.(self_attn\.[qkvo]_proj"
    r"|mlp\.(shared_mlp\.|experts\.\d+\.)?(gate|up|down)_proj)\.weight"
)


def save_hy3_fp8_checkpoints(directory: Path) -> tuple[Path, Path]:
    """
    Saves a small random Hy3 model in the FP8 format of tencent/Hy3-FP8,
    and the exact dequantization of its FP8 weights in the format of tencent/Hy3.
    """
    torch.manual_seed(0)
    config = HYV3Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=64,
    )
    cast(Any, HYV3ForCausalLM(config)).to(torch.bfloat16).save_pretrained(
        directory / "bf16"
    )
    tensors = load_file(directory / "bf16" / "model.safetensors")

    fp8_tensors = {}
    dequantized_tensors = {}
    for key, tensor in tensors.items():
        if not HY3_FP8_WEIGHT.fullmatch(key):
            fp8_tensors[key] = tensor
            dequantized_tensors[key] = tensor
            continue

        module = key.removesuffix(".weight")
        fp8_max = torch.finfo(FP8).max
        # The scale is a multiplier, stored in BF16 without dimensions.
        scale = (tensor.float().abs().amax() / fp8_max).to(torch.bfloat16)
        weight = (tensor.float() / scale.float()).clamp(-fp8_max, fp8_max).to(FP8)
        fp8_tensors[key] = weight
        fp8_tensors[f"{module}.weight_scale"] = scale
        fp8_tensors[f"{module}.input_scale"] = torch.ones(1)
        dequantized_tensors[key] = (weight.float() * scale.float()).to(torch.bfloat16)

    config_dict = json.loads((directory / "bf16" / "config.json").read_text())

    fp8_path = directory / "fp8"
    fp8_path.mkdir()
    save_file(fp8_tensors, fp8_path / "model.safetensors")
    (fp8_path / "config.json").write_text(
        json.dumps(
            {
                **config_dict,
                "quantization_config": {
                    "activation_scheme": "static",
                    "ignored_layers": ["lm_head", "model.embed_tokens"],
                    "quant_method": "fp8",
                    "kv_cache_scheme": "static",
                },
            }
        )
    )

    dequantized_path = directory / "dequantized"
    dequantized_path.mkdir()
    save_file(
        dequantized_tensors,
        dequantized_path / "model.safetensors",
        metadata={"format": "pt"},
    )
    (dequantized_path / "config.json").write_text(json.dumps(config_dict))

    return fp8_path, dequantized_path


class FP8LoadingTests(unittest.TestCase):
    def test_per_tensor_scales_are_renamed(self) -> None:
        kwargs = get_fp8_loading_kwargs(
            {
                "activation_scheme": "static",
                "ignored_layers": ["lm_head", "model.embed_tokens"],
                "quant_method": "fp8",
                "kv_cache_scheme": "static",
            }
        )

        self.assertTrue(kwargs["quantization_config"].dequantize)
        self.assertEqual(
            kwargs["quantization_config"].modules_to_not_convert,
            ["lm_head", "model.embed_tokens"],
        )
        self.assertIn("key_mapping", kwargs)

    def test_block_scales_keep_their_names(self) -> None:
        kwargs = get_fp8_loading_kwargs(
            {
                "activation_scheme": "dynamic",
                "fmt": "e4m3",
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
            }
        )

        self.assertTrue(kwargs["quantization_config"].dequantize)
        self.assertNotIn("key_mapping", kwargs)

    def test_hy3_fp8_model_is_loaded_dequantized_and_saved_unquantized(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fp8_path, dequantized_path = save_hy3_fp8_checkpoints(Path(directory))

            model = make_model_for_loading_test(["bfloat16"])
            model.settings.model = str(fp8_path)
            model._read_fp8_quantization_config()
            model._load_model_with_dtype_fallback()

            expected_model = AutoModelForCausalLM.from_pretrained(
                dequantized_path, dtype=torch.bfloat16
            )
            parameters = dict(model.model.named_parameters())
            expected_parameters = dict(expected_model.named_parameters())
            self.assertEqual(parameters.keys(), expected_parameters.keys())
            for name, parameter in parameters.items():
                with self.subTest(parameter=name):
                    self.assertTrue(torch.equal(parameter, expected_parameters[name]))

            saved_path = Path(directory) / "saved"
            model.model.save_pretrained(str(saved_path))

            saved_tensors = load_file(saved_path / "model.safetensors")
            expected_tensors = load_file(dequantized_path / "model.safetensors")
            self.assertEqual(saved_tensors.keys(), expected_tensors.keys())
            for key, tensor in saved_tensors.items():
                with self.subTest(tensor=key):
                    self.assertTrue(torch.equal(tensor, expected_tensors[key]))

            saved_config = json.loads((saved_path / "config.json").read_text())
            self.assertNotIn("quantization_config", saved_config)

    def test_another_model_is_reloaded_with_its_own_quantization(self) -> None:
        # With evaluate_model, reset_model() loads another model than the one
        # loaded first, e.g. a model exported from an FP8 model.
        with tempfile.TemporaryDirectory() as directory:
            fp8_path, dequantized_path = save_hy3_fp8_checkpoints(Path(directory))
            expected_model = AutoModelForCausalLM.from_pretrained(
                dequantized_path, dtype=torch.bfloat16
            )
            expected_parameters = dict(expected_model.named_parameters())

            for first_path, second_path in [
                (fp8_path, dequantized_path),
                (dequantized_path, fp8_path),
            ]:
                with self.subTest(first=first_path.name, second=second_path.name):
                    model = make_model_for_loading_test(["bfloat16"])
                    model.settings.model = str(first_path)
                    model._read_fp8_quantization_config()
                    model._load_model_with_dtype_fallback()

                    model.settings.model = str(second_path)
                    model.needs_reload = False
                    model.reset_model()

                    self.assertIsNone(
                        getattr(model.model.config, "quantization_config", None)
                    )
                    parameters = dict(model.model.named_parameters())
                    self.assertEqual(parameters.keys(), expected_parameters.keys())
                    for name, parameter in parameters.items():
                        self.assertTrue(
                            torch.equal(parameter, expected_parameters[name]), name
                        )

    def test_refuses_4_bit_quantization_of_fp8_weights(self) -> None:
        model = make_model_for_loading_test(["auto"])
        model.settings.quantization = QuantizationMethod.BNB_4BIT

        with patch(
            "heretic.model.get_fp8_quantization_config",
            return_value={"quant_method": "fp8"},
        ):
            with self.assertRaises(Exception) as raised:
                model._read_fp8_quantization_config()

        self.assertIn("test-model are stored in FP8", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
