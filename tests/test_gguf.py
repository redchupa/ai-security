# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from heretic.model import is_gguf_model


class IsGgufModelTests(unittest.TestCase):
    def test_gguf_file(self) -> None:
        self.assertTrue(is_gguf_model("models/qwen2.5-0.5b-instruct-q4_k_m.gguf"))
        self.assertTrue(is_gguf_model("MODEL.GGUF"))

    def test_local_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertFalse(is_gguf_model(directory))

            (Path(directory) / "model-q4_k_m.gguf").touch()
            self.assertTrue(is_gguf_model(directory))

            # With a Transformers configuration, the directory loads normally,
            # even if it contains GGUF files as well.
            (Path(directory) / "config.json").touch()
            self.assertFalse(is_gguf_model(directory))

    def test_hub_repository(self) -> None:
        with mock.patch(
            "huggingface_hub.list_repo_files",
            return_value=[".gitattributes", "README.md", "q4_k_m/model.gguf"],
        ) as list_repo_files:
            self.assertTrue(is_gguf_model("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "abc123"))

        list_repo_files.assert_called_once_with(
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            revision="abc123",
        )

        with mock.patch(
            "huggingface_hub.list_repo_files",
            return_value=["config.json", "model.safetensors", "model.gguf"],
        ):
            self.assertFalse(is_gguf_model("org/model-with-both-formats"))

    def test_unreachable_hub_repository(self) -> None:
        # Such errors are left to the regular loading code to report.
        with mock.patch(
            "huggingface_hub.list_repo_files",
            side_effect=OSError("no network connection"),
        ):
            self.assertFalse(is_gguf_model("org/model"))


if __name__ == "__main__":
    unittest.main()
