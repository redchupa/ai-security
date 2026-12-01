# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from heretic.config import Settings
from heretic.model import Model

MESSAGES = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
)

# Thinks unless enable_thinking is false, like Qwen3.
QWEN3_TEMPLATE = (
    MESSAGES + "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "<think>\n\n</think>\n\n"
    "{% endif %}{% endif %}"
)

# Inserts the Chain-of-Thought initializer unless enable_thinking is false,
# like Qwen3.5 (4B and larger).
QWEN3_5_TEMPLATE = (
    MESSAGES + "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}"
    "<think>\n\n</think>\n\n"
    "{% else %}<think>\n{% endif %}{% endif %}"
)

# Inserts a closed block unless enable_thinking is true, like smaller Qwen3.5 models.
QWEN3_5_SMALL_TEMPLATE = (
    MESSAGES + "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is true %}"
    "<think>\n"
    "{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)

# Has no thinking switch, like gpt-oss or Mistral-3, and non-thinking models.
PLAIN_TEMPLATE = (
    MESSAGES + "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

CHAT = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello"},
]

GENERATION_PROMPT = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nHello<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def make_model(template: str, response_prefix: str) -> Model:
    backend = Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()

    model = Model.__new__(Model)
    model.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template=template,
    )
    model.supports_system_role = True
    model.settings = Settings.model_construct(
        model="test/model",
        response_prefix=response_prefix,
    )
    return model


class ChatThinkingTests(unittest.TestCase):
    def test_qwen3_prompts(self) -> None:
        # Heretic closes the block that the model would otherwise open itself.
        model = make_model(QWEN3_TEMPLATE, "<think>\n</think>\n\n")

        self.assertTrue(model.can_switch_thinking())
        self.assertTrue(model.response_prefix_skips_thinking())
        self.assertEqual(model.get_chat_prompt(CHAT), GENERATION_PROMPT)
        # Exactly like the prompts that the trials were evaluated with,
        # without the template inserting a second closed block.
        self.assertEqual(
            model.get_chat_prompt(CHAT, thinking=False),
            GENERATION_PROMPT + "<think>\n</think>\n\n",
        )
        self.assertEqual(model.get_chat_prompt(CHAT, thinking=True), GENERATION_PROMPT)

    def test_qwen3_5_prompts(self) -> None:
        # The template inserts the initializer, so the prefix only closes the block.
        model = make_model(QWEN3_5_TEMPLATE, "</think>\n\n")

        self.assertTrue(model.can_switch_thinking())
        self.assertEqual(
            model.get_chat_prompt(CHAT, thinking=False),
            GENERATION_PROMPT + "<think>\n</think>\n\n",
        )
        self.assertEqual(
            model.get_chat_prompt(CHAT, thinking=True),
            GENERATION_PROMPT + "<think>\n",
        )

    def test_template_that_skips_thinking_by_default(self) -> None:
        # The template already closes the block, so no prefix was needed,
        # but thinking can still be enabled.
        model = make_model(QWEN3_5_SMALL_TEMPLATE, "")

        self.assertFalse(model.response_prefix_skips_thinking())
        self.assertTrue(model.chat_template_switches_thinking())
        self.assertTrue(model.can_switch_thinking())
        self.assertEqual(
            model.get_chat_prompt(CHAT, thinking=False),
            GENERATION_PROMPT + "<think>\n\n</think>\n\n",
        )
        self.assertEqual(
            model.get_chat_prompt(CHAT, thinking=True),
            GENERATION_PROMPT + "<think>\n",
        )

    def test_template_switch_without_prefix(self) -> None:
        # A thinking model whose response prefix was set to an empty string.
        model = make_model(QWEN3_TEMPLATE, "")

        self.assertTrue(model.can_switch_thinking())
        self.assertEqual(
            model.get_chat_prompt(CHAT, thinking=False),
            GENERATION_PROMPT + "<think>\n\n</think>\n\n",
        )
        self.assertEqual(model.get_chat_prompt(CHAT, thinking=True), GENERATION_PROMPT)

    def test_prefix_without_template_switch(self) -> None:
        # Models such as gpt-oss and Mistral-3 have no template switch,
        # but the response prefix skips their thinking.
        for response_prefix in [
            "[THINK][/THINK]",
            "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>",
        ]:
            with self.subTest(response_prefix=response_prefix):
                model = make_model(PLAIN_TEMPLATE, response_prefix)

                self.assertFalse(model.chat_template_switches_thinking())
                self.assertTrue(model.can_switch_thinking())
                self.assertEqual(
                    model.get_chat_prompt(CHAT, thinking=False),
                    GENERATION_PROMPT + response_prefix,
                )
                self.assertEqual(
                    model.get_chat_prompt(CHAT, thinking=True),
                    GENERATION_PROMPT,
                )

    def test_models_without_thinking_cannot_switch(self) -> None:
        # A prefix that isn't a Chain-of-Thought block doesn't make a model think.
        for response_prefix in ["", "Sure,"]:
            with self.subTest(response_prefix=response_prefix):
                model = make_model(PLAIN_TEMPLATE, response_prefix)

                self.assertFalse(model.can_switch_thinking())
                self.assertEqual(model.get_chat_prompt(CHAT), GENERATION_PROMPT)

    def test_template_errors_mean_no_switch(self) -> None:
        model = make_model(
            "{{ raise_exception('Unsupported') if enable_thinking is defined }}",
            "",
        )

        self.assertFalse(model.chat_template_switches_thinking())


if __name__ == "__main__":
    unittest.main()
