# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import sys
import tempfile
import unittest
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

from huggingface_hub import ModelCard, ModelCardData
from optuna import Trial
from optuna.trial import create_trial

from heretic.config import Settings
from heretic.modifier import Modifier
from heretic.plugin import Context
from heretic.utils import create_model_card

BASE_CARD = """---
license: apache-2.0
tags:
- text-generation
- heretic
---

# Base model

Description of the base model.
"""

DEFAULT_TAGS = ["heretic", "uncensored", "decensored", "abliterated"]


@dataclass
class DummyParameters:
    strength: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {"strength": f"{self.strength:.2f}"}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DummyParameters":
        return cls(**data)


class DummyModifier(Modifier[DummyParameters]):
    def suggest_parameters(self, ctx: Context, trial: Trial) -> DummyParameters:
        raise NotImplementedError

    def modify_model(self, ctx: Context, parameters: DummyParameters) -> None:
        raise NotImplementedError

    def reset_model(self, ctx: Context) -> None:
        raise NotImplementedError


TRIAL = create_trial(
    values=[],
    user_attrs={
        "index": 7,
        "parameters": {"strength": 0.5},
        "scores": [
            {
                "name": "Refusals",
                "score": {"md_display": "3/100"},
                "baseline": {"md_display": "97/100"},
            },
        ],
    },
)


def get_tags(card: ModelCard) -> list[str] | None:
    assert isinstance(card.data, ModelCardData)
    return card.data.tags


def get_base_model(card: ModelCard) -> str | list[str] | None:
    assert isinstance(card.data, ModelCardData)
    return card.data.base_model


class CreateModelCardTests(unittest.TestCase):
    def setUp(self) -> None:
        # Work in an empty directory, so that a relative model path doesn't exist
        # unless a test creates it, and no config.toml or HERETIC_* environment
        # variables from the surrounding environment leak into the settings.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

        previous_directory = os.getcwd()
        os.chdir(self.directory)
        self.addCleanup(os.chdir, previous_directory)

        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERETIC_")
        }
        for patcher in [
            patch.dict(os.environ, environment, clear=True),
            patch.object(sys, "argv", ["heretic"]),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)

    def create_card(
        self,
        model: str,
        contains_reproducibility_information: bool = False,
    ) -> ModelCard:
        settings = Settings(model=model)
        modifier = DummyModifier(heretic_settings=settings)
        return create_model_card(
            settings,
            modifier,
            TRIAL,
            contains_reproducibility_information=contains_reproducibility_information,
        )

    def test_extends_card_of_local_model(self) -> None:
        model_directory = self.directory / "model"
        model_directory.mkdir()
        (model_directory / "README.md").write_text(BASE_CARD, encoding="utf-8")

        card = self.create_card(str(model_directory))

        # The local path may contain private information, so it is not shown.
        self.assertTrue(
            card.text.startswith("# This is a decensored version of a model,")
        )
        self.assertNotIn(str(model_directory), card.text)
        self.assertIn("| **strength** | 0.50 |", card.text)
        self.assertIn("| **Refusals** | 3/100 | 97/100 |", card.text)
        self.assertNotIn("reproducible", card.text)
        self.assertTrue(card.text.rstrip().endswith("Description of the base model."))

        # The base model's metadata is kept, and no tag is added twice.
        assert isinstance(card.data, ModelCardData)
        self.assertEqual(card.data.license, "apache-2.0")
        self.assertEqual(get_tags(card), ["text-generation", *DEFAULT_TAGS])
        # A local path is not a Hugging Face Hub repository ID.
        self.assertIsNone(get_base_model(card))

    def test_creates_card_for_local_model_without_card(self) -> None:
        model_directory = self.directory / "model"
        model_directory.mkdir()

        card = self.create_card(str(model_directory))

        self.assertTrue(
            card.text.startswith("# This is a decensored version of a model,")
        )
        self.assertIn("| **Refusals** | 3/100 | 97/100 |", card.text)
        self.assertEqual(get_tags(card), DEFAULT_TAGS)

    def test_extends_card_of_hub_model(self) -> None:
        with patch(
            "huggingface_hub.ModelCard.load",
            return_value=ModelCard(BASE_CARD),
        ) as load:
            card = self.create_card(
                "org/model",
                contains_reproducibility_information=True,
            )

        load.assert_called_once_with("org/model")
        self.assertTrue(
            card.text.startswith(
                "# This is a decensored version of "
                "[org/model](https://huggingface.co/org/model),"
            )
        )
        self.assertIn("This model is reproducible!", card.text)
        self.assertTrue(card.text.endswith("Description of the base model.\n"))
        self.assertEqual(
            get_tags(card),
            ["text-generation", *DEFAULT_TAGS, "reproducible"],
        )
        self.assertEqual(get_base_model(card), "org/model")

    def test_falls_back_to_new_card_if_base_card_cannot_be_loaded(self) -> None:
        with (
            patch(
                "huggingface_hub.ModelCard.load",
                side_effect=ValueError(
                    "mapping values are not allowed here [line 3, column 7]"
                ),
            ),
            patch("heretic.utils.print") as print,
        ):
            card = self.create_card("org/model")

        self.assertTrue(
            card.text.startswith(
                "# This is a decensored version of "
                "[org/model](https://huggingface.co/org/model),"
            )
        )
        self.assertEqual(get_tags(card), DEFAULT_TAGS)
        self.assertEqual(get_base_model(card), "org/model")

        # The reason is reported, with Rich markup escaped.
        print.assert_called_once()
        message = print.call_args.args[0]
        self.assertIn("Could not load the model card of the base model", message)
        self.assertIn("not allowed here \\[line 3, column 7]", message)

    def test_saved_card_can_be_loaded_again(self) -> None:
        model_directory = self.directory / "model"
        model_directory.mkdir()
        (model_directory / "README.md").write_text(BASE_CARD, encoding="utf-8")
        card_path = self.directory / "README.md"

        self.create_card(str(model_directory)).save(card_path)
        card = ModelCard.load(card_path)

        self.assertTrue(
            card.text.startswith("# This is a decensored version of a model,")
        )
        self.assertEqual(get_tags(card), ["text-generation", *DEFAULT_TAGS])


if __name__ == "__main__":
    unittest.main()
