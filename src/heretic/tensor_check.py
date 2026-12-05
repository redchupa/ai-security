# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from dataclasses import replace
from pathlib import Path

import huggingface_hub
from huggingface_hub.utils import TensorInfo
from rich.markup import escape

from .model import get_fp8_quantization_config
from .utils import format_exception, print

# The kinds of differences found by compare_tensors, in the order in which they are
# printed, with their descriptions.
DIFFERENCE_KINDS = {
    "missing": "missing",
    "added": "added",
    "shape": "with another shape",
    "dtype": "with another dtype",
}

# The last parts of the names of the tensors that checkpoints store with FP8 weights:
# the scales of the weights and of their inputs, under the names that Transformers
# expects and those that checkpoints with one scale per weight matrix use instead
# (see PER_TENSOR_FP8_SCALE_NAMES).
FP8_SCALE_NAMES = {
    "weight_scale_inv",
    "activation_scale",
    "weight_scale",
    "input_scale",
}


def get_tensors(
    model: str,
    revision: str | None = None,
    token: str | None = None,
) -> dict[str, TensorInfo]:
    """
    Returns the dtype and shape of each tensor in the safetensors files of a model,
    by tensor name. Only the headers of the files are read, not the tensors.

    The model is a local directory or a Hugging Face repository. A repository is
    read from the Hub if a token is given, and from the local cache otherwise
    (where Transformers stores the files of the models it loads).
    """

    if token is not None:
        metadata = huggingface_hub.get_safetensors_metadata(
            model,
            revision=revision,
            token=token,
        )
    else:
        if not Path(model).is_dir():
            model = huggingface_hub.snapshot_download(
                model,
                revision=revision,
                local_files_only=True,
            )
        metadata = huggingface_hub.get_local_safetensors_metadata(model)

    return {
        name: info
        for file in metadata.files_metadata.values()
        for name, info in file.tensors.items()
    }


def compare_tensors(
    source: dict[str, TensorInfo],
    saved: dict[str, TensorInfo],
) -> dict[str, list[str]]:
    """
    Compares the tensors of a saved model with those of its source checkpoint,
    and returns the sorted names of the tensors that differ, by kind of difference
    (see DIFFERENCE_KINDS): "missing" from the saved model, "added" to it, or saved
    with another shape, or with the same shape but another dtype. Kinds without
    differences are left out, so the result is empty if the tensors match.
    """

    differences: dict[str, list[str]] = {}

    for name in sorted(source.keys() | saved.keys()):
        if name not in saved:
            kind = "missing"
        elif name not in source:
            kind = "added"
        elif saved[name].shape != source[name].shape:
            kind = "shape"
        elif saved[name].dtype != source[name].dtype:
            kind = "dtype"
        else:
            continue

        differences.setdefault(kind, []).append(name)

    return differences


def dequantize_tensors(
    source: dict[str, TensorInfo],
    saved: dict[str, TensorInfo],
) -> dict[str, TensorInfo]:
    """
    Returns the tensors of a source checkpoint whose weights are stored in FP8,
    as they are saved after loading the model from it. Loading dequantizes the
    FP8 weights to the model's dtype (see get_fp8_loading_kwargs), so they are
    saved in that dtype, which is taken from the saved model, and without their
    scales.
    """

    return {
        name: (
            replace(tensor, dtype=saved[name].dtype)
            if tensor.dtype.startswith("F8_") and name in saved
            else tensor
        )
        for name, tensor in source.items()
        if name.rpartition(".")[2] not in FP8_SCALE_NAMES
    }


def check_tensors(
    source_model: str,
    source_revision: str | None,
    saved_model: str,
    token: str | None = None,
) -> dict[str, list[str]] | None:
    """
    Compares the tensors of a saved or uploaded model with those of the source
    checkpoint, and prints the result. The model is read as described for
    get_tensors, so an uploaded model is read from the Hub if a token is given.
    If the weights of the source checkpoint are stored in FP8 (see
    get_fp8_quantization_config), they are compared as dequantized (see
    dequantize_tensors). Returns the differences (see compare_tensors),
    or None if either model couldn't be read.
    """

    try:
        source = get_tensors(source_model, source_revision)
        saved = get_tensors(saved_model, token=token)
        # Set if the weights were dequantized when loading the model
        # (see Model._read_fp8_quantization_config, which reads it the same way).
        fp8_quantization_config = get_fp8_quantization_config(
            source_model, source_revision
        )
    except Exception as error:
        print(
            "* [yellow]Could not compare the tensors with those of the source "
            f"checkpoint: {escape(format_exception(error))}[/]"
        )
        return None

    if fp8_quantization_config is not None:
        source = dequantize_tensors(source, saved)
        print(
            "* The FP8 weights of the source checkpoint are compared as dequantized, "
            "without their scales"
        )

    differences = compare_tensors(source, saved)

    if not differences:
        print(
            f"* All [bold]{len(source)}[/] tensors have the same names, dtypes "
            "and shapes as in the source checkpoint"
        )
        return differences

    print(
        "* [yellow]Differences from the "
        f"[bold]{len(source)}[/] tensors of the source checkpoint:[/]"
    )

    for kind, description in DIFFERENCE_KINDS.items():
        names = differences.get(kind)
        if not names:
            continue

        name = names[0]
        example = name
        if kind == "shape":
            example += f": {source[name].shape} -> {saved[name].shape}"
        elif kind == "dtype":
            example += f": {source[name].dtype} -> {saved[name].dtype}"
        if len(names) > 1:
            example = f"such as {example}"

        print(f"  * [yellow][bold]{len(names)}[/] {description} ({escape(example)})[/]")

    return differences
