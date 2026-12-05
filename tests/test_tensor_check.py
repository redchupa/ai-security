# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import tempfile
import unittest
from pathlib import Path
from typing import Literal
from unittest import mock

import torch
from huggingface_hub.utils import (
    SafetensorsFileMetadata,
    SafetensorsRepoMetadata,
    TensorInfo,
)
from rich.text import Text
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

from heretic.tensor_check import check_tensors, compare_tensors, get_tensors

# The tensors of a source checkpoint, as in models that keep some tensors
# in float32 (such as A_log in Qwen3-Next and NemotronH).
SOURCE = {
    "embed.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
    "layers.0.A_log": torch.zeros(4, dtype=torch.float32),
    "layers.0.down_proj.weight": torch.zeros(4, 8, dtype=torch.bfloat16),
    "lm_head.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
}


def info(dtype: Literal["BF16", "F32"], *shape: int) -> TensorInfo:
    return TensorInfo(dtype=dtype, shape=list(shape), data_offsets=(0, 0))


def summary(tensors: dict[str, TensorInfo]) -> dict[str, tuple[str, list[int]]]:
    return {name: (tensor.dtype, tensor.shape) for name, tensor in tensors.items()}


SOURCE_SUMMARY = {
    "embed.weight": ("BF16", [8, 4]),
    "layers.0.A_log": ("F32", [4]),
    "layers.0.down_proj.weight": ("BF16", [4, 8]),
    "lm_head.weight": ("BF16", [8, 4]),
}

FP8 = torch.float8_e4m3fn

# The tensors of a checkpoint whose weights are stored in FP8, each with a scale
# and a scale for its inputs: for the attention under the names of checkpoints
# with one scale per weight matrix (as tencent/Hy3-FP8, see test_model_loading.py),
# and for the expert under the names that Transformers expects.
FP8_SOURCE = {
    "embed.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
    "layers.0.expert_bias": torch.zeros(2, dtype=torch.float32),
    "layers.0.experts.0.down_proj.activation_scale": torch.ones(1),
    "layers.0.experts.0.down_proj.weight": torch.zeros(4, 8, dtype=FP8),
    "layers.0.experts.0.down_proj.weight_scale_inv": torch.ones(1, 1),
    "layers.0.self_attn.o_proj.input_scale": torch.ones(1),
    "layers.0.self_attn.o_proj.weight": torch.zeros(4, 4, dtype=FP8),
    "layers.0.self_attn.o_proj.weight_scale": torch.ones((), dtype=torch.bfloat16),
    "lm_head.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
}

# The tensors of that model as Heretic saves it, after loading it with the FP8
# weights dequantized to bfloat16.
DEQUANTIZED = {
    "embed.weight": FP8_SOURCE["embed.weight"],
    "layers.0.expert_bias": FP8_SOURCE["layers.0.expert_bias"],
    "layers.0.experts.0.down_proj.weight": torch.zeros(4, 8, dtype=torch.bfloat16),
    "layers.0.self_attn.o_proj.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
    "lm_head.weight": FP8_SOURCE["lm_head.weight"],
}

# The line that check_tensors prints before its result for such a checkpoint.
FP8_LINE = (
    "* The FP8 weights of the source checkpoint are compared as dequantized, "
    "without their scales"
)


def save_fp8_checkpoint(directory: str, quant_method: str = "fp8") -> None:
    save_file(FP8_SOURCE, Path(directory) / "model.safetensors")
    (Path(directory) / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "activation_scheme": "static",
                    "quant_method": quant_method,
                },
            }
        ),
        encoding="utf-8",
    )


class GetTensorsTests(unittest.TestCase):
    def test_single_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            save_file(SOURCE, Path(directory) / "model.safetensors")

            self.assertEqual(summary(get_tensors(directory)), SOURCE_SUMMARY)

    def test_sharded_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            shards = {
                "model-00001-of-00002.safetensors": ["embed.weight", "layers.0.A_log"],
                "model-00002-of-00002.safetensors": [
                    "layers.0.down_proj.weight",
                    "lm_head.weight",
                ],
            }
            weight_map = {}
            for filename, names in shards.items():
                save_file(
                    {name: SOURCE[name] for name in names},
                    Path(directory) / filename,
                )
                weight_map.update({name: filename for name in names})
            (Path(directory) / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": weight_map}),
                encoding="utf-8",
            )

            self.assertEqual(summary(get_tensors(directory)), SOURCE_SUMMARY)

    def test_cached_repository(self) -> None:
        # A model loaded from the Hub is read from the local cache, without a network
        # connection, at the commit it was loaded from, or at the cached main branch.
        with tempfile.TemporaryDirectory() as cache:
            commit = "0123456789abcdef0123456789abcdef01234567"
            repository = Path(cache) / "models--org--model"
            snapshot = repository / "snapshots" / commit
            snapshot.mkdir(parents=True)
            save_file(SOURCE, snapshot / "model.safetensors")
            (repository / "refs").mkdir()
            (repository / "refs" / "main").write_text(commit, encoding="utf-8")

            with mock.patch("huggingface_hub.constants.HF_HUB_CACHE", cache):
                self.assertEqual(
                    summary(get_tensors("org/model", commit)),
                    SOURCE_SUMMARY,
                )
                self.assertEqual(summary(get_tensors("org/model")), SOURCE_SUMMARY)

    def test_hub_repository(self) -> None:
        # With a token, the repository is read from the Hub (after uploading to it).
        metadata = SafetensorsRepoMetadata(
            metadata=None,
            sharded=False,
            weight_map={"embed.weight": "model.safetensors"},
            files_metadata={
                "model.safetensors": SafetensorsFileMetadata(
                    metadata={},
                    tensors={"embed.weight": info("BF16", 8, 4)},
                ),
            },
        )

        with mock.patch(
            "huggingface_hub.get_safetensors_metadata",
            return_value=metadata,
        ) as get_safetensors_metadata:
            tensors = get_tensors("user/model-heretic", token="hf_token")

        self.assertEqual(summary(tensors), {"embed.weight": ("BF16", [8, 4])})
        get_safetensors_metadata.assert_called_once_with(
            "user/model-heretic",
            revision=None,
            token="hf_token",
        )


class CompareTensorsTests(unittest.TestCase):
    def test_same_tensors(self) -> None:
        source = {"a": info("BF16", 2, 3), "b": info("F32", 3)}
        saved = {"b": info("F32", 3), "a": info("BF16", 2, 3)}

        self.assertEqual(compare_tensors(source, saved), {})

    def test_kinds_of_differences(self) -> None:
        source = {
            "same": info("BF16", 2),
            "missing.2": info("BF16", 2),
            "missing.1": info("BF16", 2),
            "shape": info("BF16", 2, 3),
            # Another shape takes precedence over another dtype.
            "shape_and_dtype": info("F32", 4),
            "dtype": info("F32", 4),
        }
        saved = {
            "same": info("BF16", 2),
            "added": info("BF16", 2),
            "shape": info("BF16", 3, 2),
            "shape_and_dtype": info("BF16", 2, 2),
            "dtype": info("BF16", 4),
        }

        self.assertEqual(
            compare_tensors(source, saved),
            {
                "missing": ["missing.1", "missing.2"],
                "added": ["added"],
                "shape": ["shape", "shape_and_dtype"],
                "dtype": ["dtype"],
            },
        )


class CheckTensorsTests(unittest.TestCase):
    def check(
        self,
        source: str,
        saved: str,
        source_revision: str | None = None,
    ) -> tuple[object, str]:
        with mock.patch("heretic.tensor_check.print") as print_mock:
            differences = check_tensors(source, source_revision, saved)

        output = "\n".join(
            Text.from_markup(call.args[0]).plain for call in print_mock.call_args_list
        )
        return differences, output

    def test_same_tensors(self) -> None:
        with (
            tempfile.TemporaryDirectory() as source,
            tempfile.TemporaryDirectory() as saved,
        ):
            save_file(SOURCE, Path(source) / "model.safetensors")
            save_file(SOURCE, Path(saved) / "model.safetensors")

            differences, output = self.check(source, saved)

        self.assertEqual(differences, {})
        self.assertEqual(
            output,
            "* All 4 tensors have the same names, dtypes and shapes "
            "as in the source checkpoint",
        )

    def test_different_tensors(self) -> None:
        with (
            tempfile.TemporaryDirectory() as source,
            tempfile.TemporaryDirectory() as saved,
        ):
            save_file(SOURCE, Path(source) / "model.safetensors")
            # As Transformers saves such a model when it loads every tensor in
            # bfloat16, and leaves out the language model head because it is
            # tied to the embeddings.
            save_file(
                {
                    "embed.weight": SOURCE["embed.weight"],
                    "layers.0.A_log": SOURCE["layers.0.A_log"].bfloat16(),
                    "layers.0.down_proj.weight": torch.zeros(8, 4),
                    "layers.0.down_proj.bias": torch.zeros(4),
                    "layers.0.up_proj.weight": torch.zeros(8, 4),
                },
                Path(saved) / "model.safetensors",
            )

            differences, output = self.check(source, saved)

        self.assertEqual(
            differences,
            {
                "missing": ["lm_head.weight"],
                "added": ["layers.0.down_proj.bias", "layers.0.up_proj.weight"],
                "shape": ["layers.0.down_proj.weight"],
                "dtype": ["layers.0.A_log"],
            },
        )
        self.assertEqual(
            output.splitlines(),
            [
                "* Differences from the 4 tensors of the source checkpoint:",
                "  * 1 missing (lm_head.weight)",
                "  * 2 added (such as layers.0.down_proj.bias)",
                "  * 1 with another shape (layers.0.down_proj.weight: [4, 8] -> [8, 4])",
                "  * 1 with another dtype (layers.0.A_log: F32 -> BF16)",
            ],
        )

    def test_unreadable_model(self) -> None:
        # E.g. a source model that has no safetensors files.
        with (
            tempfile.TemporaryDirectory() as source,
            tempfile.TemporaryDirectory() as saved,
        ):
            (Path(source) / "pytorch_model.bin").touch()
            save_file(SOURCE, Path(saved) / "model.safetensors")

            differences, output = self.check(source, saved)

        self.assertIsNone(differences)
        self.assertTrue(
            output.startswith(
                "* Could not compare the tensors with those of the source checkpoint: "
            ),
            output,
        )

    def test_model_saved_by_transformers(self) -> None:
        # Loading a model and saving it again leaves its tensors unchanged,
        # at least for a simple architecture like this.
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=False,
        )

        with (
            tempfile.TemporaryDirectory() as source,
            tempfile.TemporaryDirectory() as saved,
        ):
            LlamaForCausalLM(config).bfloat16().save_pretrained(source)
            LlamaForCausalLM.from_pretrained(source).save_pretrained(saved)

            differences, output = self.check(source, saved)

        self.assertEqual(differences, {})
        self.assertIn("All 21 tensors", output)

    def test_fp8_checkpoint(self) -> None:
        # The scales of the FP8 weights, and the dtypes in which the weights are
        # saved after dequantizing them, are not differences.
        with (
            tempfile.TemporaryDirectory() as source,
            tempfile.TemporaryDirectory() as saved,
        ):
            save_fp8_checkpoint(source)
            save_file(DEQUANTIZED, Path(saved) / "model.safetensors")

            differences, output = self.check(source, saved)

        self.assertEqual(differences, {})
        self.assertEqual(
            output.splitlines(),
            [
                FP8_LINE,
                (
                    "* All 5 tensors have the same names, dtypes and shapes "
                    "as in the source checkpoint"
                ),
            ],
        )

    def test_fp8_checkpoint_with_other_differences(self) -> None:
        with (
            tempfile.TemporaryDirectory() as source,
            tempfile.TemporaryDirectory() as saved,
        ):
            save_fp8_checkpoint(source)
            # Without one FP8 weight, as if Transformers didn't load its layer,
            # but with the scale of another, which isn't saved once dequantized.
            tensors = {
                **DEQUANTIZED,
                "layers.0.expert_bias": torch.zeros(2, dtype=torch.bfloat16),
                "layers.0.experts.0.down_proj.weight": torch.zeros(8, 4),
                "layers.0.experts.0.down_proj.weight_scale_inv": torch.ones(1, 1),
            }
            del tensors["layers.0.self_attn.o_proj.weight"]
            save_file(tensors, Path(saved) / "model.safetensors")

            differences, output = self.check(source, saved)

        self.assertEqual(
            differences,
            {
                "missing": ["layers.0.self_attn.o_proj.weight"],
                "added": ["layers.0.experts.0.down_proj.weight_scale_inv"],
                "shape": ["layers.0.experts.0.down_proj.weight"],
                "dtype": ["layers.0.expert_bias"],
            },
        )
        self.assertEqual(
            output.splitlines(),
            [
                FP8_LINE,
                "* Differences from the 5 tensors of the source checkpoint:",
                "  * 1 missing (layers.0.self_attn.o_proj.weight)",
                "  * 1 added (layers.0.experts.0.down_proj.weight_scale_inv)",
                (
                    "  * 1 with another shape "
                    "(layers.0.experts.0.down_proj.weight: [4, 8] -> [8, 4])"
                ),
                "  * 1 with another dtype (layers.0.expert_bias: F32 -> BF16)",
            ],
        )

    def test_fp8_tensors_of_checkpoint_that_is_not_dequantized(self) -> None:
        # Only the weights of checkpoints whose quantization method is "fp8" are
        # loaded dequantized, so the FP8 tensors of others are compared as stored.
        with (
            tempfile.TemporaryDirectory() as source,
            tempfile.TemporaryDirectory() as saved,
        ):
            save_fp8_checkpoint(source, quant_method="compressed-tensors")
            save_file(DEQUANTIZED, Path(saved) / "model.safetensors")

            differences, output = self.check(source, saved)

        self.assertEqual(
            differences,
            {
                "missing": [
                    "layers.0.experts.0.down_proj.activation_scale",
                    "layers.0.experts.0.down_proj.weight_scale_inv",
                    "layers.0.self_attn.o_proj.input_scale",
                    "layers.0.self_attn.o_proj.weight_scale",
                ],
                "dtype": [
                    "layers.0.experts.0.down_proj.weight",
                    "layers.0.self_attn.o_proj.weight",
                ],
            },
        )
        self.assertEqual(
            output.splitlines()[0],
            "* Differences from the 9 tensors of the source checkpoint:",
        )

    def test_fp8_configuration_is_read_at_source_revision(self) -> None:
        # As when the model was loaded (see Model._read_fp8_quantization_config).
        commit = "0123456789abcdef0123456789abcdef01234567"

        with (
            mock.patch("heretic.tensor_check.get_tensors", return_value={}),
            mock.patch(
                "heretic.tensor_check.get_fp8_quantization_config",
                return_value=None,
            ) as get_fp8_quantization_config,
        ):
            self.check("org/model", "user/model-heretic", commit)

        get_fp8_quantization_config.assert_called_once_with("org/model", commit)


if __name__ == "__main__":
    unittest.main()
