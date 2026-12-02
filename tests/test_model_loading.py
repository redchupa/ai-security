# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import torch

from heretic.config import QuantizationMethod
from heretic.model import Model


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


if __name__ == "__main__":
    unittest.main()
