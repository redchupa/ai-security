# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest
from typing import cast

from heretic.config import DatasetSpecification
from heretic.config import Settings as HereticSettings
from heretic.scorer import Context, Scorer
from heretic.scorers.bert_classifier import BERTClassifier
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.kl_divergence import KLDivergence
from heretic.scorers.response_length import ResponseLength
from heretic.utils import Prompt


class EmptyPromptsContext:
    # Prompt sets can be empty, e.g. when they come from a text file without
    # any non-empty lines.
    def load_prompts(self, specification: DatasetSpecification) -> list[Prompt]:
        return []


class EmptyScorerPromptsTests(unittest.TestCase):
    def test_scorers_reject_empty_prompt_sets(self) -> None:
        scorer_classes: list[type[Scorer]] = [
            KeywordRate,
            KLDivergence,
            ResponseLength,
            BERTClassifier,
        ]

        for scorer_class in scorer_classes:
            with self.subTest(scorer=scorer_class.__name__):
                settings_model = scorer_class.get_settings_model()
                assert settings_model is not None
                scorer = scorer_class(
                    heretic_settings=HereticSettings.model_construct(),
                    settings=settings_model(),
                )

                # Without the check, the scorers crash only later, e.g. dividing
                # by the number of prompts.
                with self.assertRaisesRegex(
                    ValueError,
                    f"{scorer_class.__name__} scorer requires at least one prompt",
                ):
                    scorer.init(cast(Context, EmptyPromptsContext()))


if __name__ == "__main__":
    unittest.main()
