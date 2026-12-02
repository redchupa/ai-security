# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
"""Additional output projection configuration for custom decoder layers."""

import os
import unittest
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from pydantic import ValidationError
from torch import nn
from transformers import (
    NemotronHConfig,
    NemotronHForCausalLM,
    PretrainedConfig,
    PreTrainedModel,
)

from heretic.config import Settings, default_layer_module_targets
from heretic.model import Model


class CustomLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Module()
        self.attention.o_proj = nn.Linear(8, 4)
        self.feedforward = nn.Module()
        self.feedforward.down_proj = nn.Linear(16, 4)


class StandardLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(8, 4)


class TinyConfig(PretrainedConfig):
    model_type = "additional-layer-modules-test"
    hidden_size = 4


class TinyModel(PreTrainedModel):
    config_class = TinyConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([StandardLayer()])


def make_model(layers, targets=None):
    model = Model.__new__(Model)
    if targets is None:
        model.settings = Settings.model_construct(model="test/model")
    else:
        model.settings = Settings.model_construct(
            model="test/model", layer_module_targets=targets
        )
    model.model = TinyModel(TinyConfig())
    model.model.model.layers = nn.ModuleList(layers)
    return model


def make_peft_model(targets):
    base_model = TinyModel(TinyConfig())
    peft_model = get_peft_model(
        base_model,
        LoraConfig(
            r=2,
            lora_alpha=2,
            target_modules=["self_attn.o_proj"],
        ),
    )
    model = Model.__new__(Model)
    model.settings = Settings.model_construct(
        model="test/model", layer_module_targets=targets
    )
    model.model = peft_model
    return model


class LayerModuleTargetsTest(unittest.TestCase):
    def setUp(self) -> None:
        # Settings parses CLI arguments by default; isolate it from unittest flags.
        argv_patch = patch("sys.argv", ["heretic"])
        argv_patch.start()
        self.addCleanup(argv_patch.stop)

    def test_settings_round_trip_targets(self):
        targets = {
            "attn.o_proj": ["attention.o_proj"],
            "mlp.down_proj": ["feedforward.down_proj"],
        }
        settings = Settings.model_validate(
            {
                "model": "test/model",
                "layer_module_targets": targets,
            }
        )

        restored = Settings.model_validate_json(settings.model_dump_json())
        self.assertEqual(
            restored.layer_module_targets,
            targets,
        )

    def test_settings_accept_custom_component(self):
        settings = Settings.model_validate(
            {
                "model": "test/model",
                "layer_module_targets": {
                    "shared_expert": ["mlp.shared_expert.down_proj"]
                },
            }
        )
        self.assertIn("shared_expert", settings.layer_module_targets)

    def test_settings_reject_blank_patterns(self):
        with self.assertRaisesRegex(ValidationError, "non-empty patterns"):
            Settings.model_validate(
                {"model": "test/model", "layer_module_targets": {"custom": [" "]}}
            )

    def test_defaults_preserve_builtin_discovery(self):
        model = make_model([StandardLayer()])

        found = model.get_layer_modules(0)

        self.assertEqual(list(found), ["attn.o_proj"])
        self.assertIs(found["attn.o_proj"][0], model.get_layers()[0].self_attn.o_proj)

    def test_configured_targets_replace_defaults(self):
        layer = StandardLayer()
        layer.self_attn.extra_o_proj = nn.Linear(8, 4)
        model = make_model([layer], {"custom": ["self_attn.extra_o_proj"]})
        found = model.get_layer_modules(0)
        self.assertEqual(list(found), ["custom"])
        self.assertIs(found["custom"][0], layer.self_attn.extra_o_proj)

    def test_empty_component_list_disables_selection(self):
        layer = CustomLayer()
        model = make_model(
            [layer],
            {"attn.o_proj": [], "mlp.down_proj": ["feedforward.down_proj"]},
        )
        self.assertEqual(list(model.get_layer_modules(0)), ["mlp.down_proj"])

    def test_default_moe_paths(self):
        class MoeLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.experts = nn.ModuleList(
                    [nn.ModuleDict({"down_proj": nn.Linear(8, 4)}) for _ in range(2)]
                )
                self.mlp.shared_expert = nn.ModuleDict({"down_proj": nn.Linear(8, 4)})

        layer = MoeLayer()
        model = make_model([layer])
        found = model.get_layer_modules(0)["mlp.down_proj"]
        self.assertEqual(len(found), 3)
        self.assertIn(layer.get_submodule("mlp.shared_expert.down_proj"), found)

    def test_default_nemotron_h_paths(self):
        # Each NemotronH layer has a single mixer: Mamba-2, an MLP, attention or MoE.
        torch.manual_seed(0)
        config = NemotronHConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            mamba_num_heads=2,
            mamba_head_dim=8,
            ssm_state_size=4,
            n_groups=1,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            moe_shared_expert_intermediate_size=8,
            n_group=1,
            topk_group=1,
            layers_block_type=["linear_attention", "mlp", "full_attention", "moe"],
        )
        model = Model.__new__(Model)
        model.settings = Settings.model_construct(
            model="test/model",
            layer_module_targets=default_layer_module_targets(),
        )
        model.model = NemotronHForCausalLM(config)

        # PEFT doesn't add adapters to the output projection of Mamba-2.
        self.assertEqual(model.get_layer_modules(0), {})
        for layer_index, (component, name) in enumerate(
            [
                ("mlp.down_proj", "mixer.down_proj"),
                ("attn.o_proj", "mixer.o_proj"),
                # The routed experts are fused into a parameter.
                ("mlp.down_proj", "mixer.shared_experts.down_proj"),
            ],
            start=1,
        ):
            layer = model.get_layers()[layer_index]
            self.assertEqual(
                model.get_layer_modules(layer_index),
                {component: [layer.get_submodule(name)]},
            )

    def test_custom_architecture_paths(self):
        model = make_model(
            [CustomLayer(), CustomLayer()],
            {
                "attn.o_proj": ["attention.o_proj"],
                "mlp.down_proj": ["feedforward.down_proj"],
            },
        )
        for i in range(2):
            found = model.get_layer_modules(i)
            self.assertEqual(set(found), {"attn.o_proj", "mlp.down_proj"})
            self.assertIs(
                found["attn.o_proj"][0], model.get_layers()[i].attention.o_proj
            )
            self.assertIs(
                found["mlp.down_proj"][0], model.get_layers()[i].feedforward.down_proj
            )

    def test_empty_configuration_selects_nothing(self):
        model = make_model([StandardLayer()], {})
        self.assertEqual(model.get_layer_modules(0), {})

    def test_missing_modules_include_diagnostics(self):
        model = make_model([CustomLayer()])
        self.assertEqual(model.get_layer_modules(0), {})
        self.assertIn(
            "attention.o_proj (8->4)",
            model.describe_unmodifiable_layer(0),
        )

    def test_glob_matches_multiple_experts(self):
        class Experts(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.experts = nn.ModuleList(
                    [nn.ModuleDict({"down_proj": nn.Linear(8, 4)}) for _ in range(3)]
                )

        model = make_model([Experts()], {"mlp.down_proj": ["mlp.experts.*.down_proj"]})
        self.assertEqual(len(model.get_layer_modules(0)["mlp.down_proj"]), 3)

    def test_pattern_can_match_only_some_layers(self):
        model = make_model(
            [CustomLayer(), StandardLayer()],
            {
                "attn.o_proj": ["self_attn.o_proj"],
                "mlp.down_proj": ["feedforward.down_proj"],
            },
        )
        self.assertEqual(list(model.get_layer_modules(1)), ["attn.o_proj"])

    def test_unmatched_pattern_selects_nothing(self):
        model = make_model([CustomLayer()], {"mlp.down_proj": ["missing.down_proj"]})
        self.assertEqual(model.get_layer_modules(0), {})

    def test_overlapping_patterns_are_deduplicated(self):
        model = make_model(
            [StandardLayer()], {"attn.o_proj": ["self_attn.o_proj", "self_attn.*"]}
        )
        found = model.get_layer_modules(0)
        self.assertEqual(len(found["attn.o_proj"]), 1)

    def test_duplicate_across_components_is_rejected(self):
        model = make_model(
            [StandardLayer()],
            {
                "attn.o_proj": ["self_attn.o_proj"],
                "mlp.down_proj": ["self_attn.o_proj"],
            },
        )
        with self.assertRaisesRegex(ValueError, "already assigned"):
            model.get_layer_modules(0)

    def test_wrapped_projection_resolves(self):
        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.base_layer = nn.Linear(8, 4)

        layer = CustomLayer()
        layer.attention.o_proj = Wrapper()
        model = make_model([layer], {"attn.o_proj": ["attention.o_proj"]})
        self.assertIs(
            model.get_layer_modules(0)["attn.o_proj"][0], layer.attention.o_proj
        )

    def test_peft_wrapper_is_atomic_for_glob_selection(self):
        model = make_peft_model({"attn.o_proj": ["self_attn.*"]})

        found = model.get_layer_modules(0)

        self.assertEqual(len(found["attn.o_proj"]), 1)
        self.assertIsInstance(found["attn.o_proj"][0], BaseTunerLayer)

    def test_peft_internals_cannot_be_selected_directly(self):
        internal_patterns = [
            ("self_attn.o_proj.base_layer", "self_attn.o_proj.base_layer"),
            ("self_attn.o_proj.lora_A.*", "self_attn.o_proj.lora_A.default"),
            ("self_attn.o_proj.lora_B.*", "self_attn.o_proj.lora_B.default"),
        ]

        for pattern, internal_name in internal_patterns:
            with self.subTest(pattern=pattern):
                model = make_peft_model({"attn.o_proj": [pattern]})
                self.assertIn(
                    internal_name,
                    dict(model.get_layers()[0].named_modules()),
                )
                self.assertEqual(model.get_layer_modules(0), {})

    def test_incompatible_output_size_is_rejected(self):
        layer = CustomLayer()
        layer.feedforward.down_proj = nn.Linear(8, 8)
        model = make_model([layer], {"mlp.down_proj": ["feedforward.down_proj"]})
        with self.assertRaisesRegex(ValueError, "out_features=8.*expected 4"):
            model.get_layer_modules(0)

    def test_broad_glob_rejects_incompatible_projections(self):
        layer = StandardLayer()
        layer.self_attn.q_proj = nn.Linear(4, 8)
        layer.self_attn.k_proj = nn.Linear(4, 2)
        layer.self_attn.v_proj = nn.Linear(4, 2)
        model = make_model([layer], {"attn.o_proj": ["self_attn.*"]})
        with self.assertRaisesRegex(ValueError, "self_attn.q_proj.*out_features=8"):
            model.get_layer_modules(0)

    def test_container_is_rejected(self):
        model = make_model([CustomLayer()], {"attn.o_proj": ["attention"]})
        with self.assertRaisesRegex(ValueError, "2D weight matrix"):
            model.get_layer_modules(0)


def get_layer_modules_before_configuration(layer: Any) -> dict[str, list[nn.Module]]:
    """The hard-coded lookup that layer_module_targets replaced (Heretic 2.1)."""
    modules: dict[str, list[nn.Module]] = {}

    def try_add(component: str, module: Any) -> None:
        if isinstance(module, nn.Module):
            modules.setdefault(component, []).append(module)

    with suppress(Exception):
        try_add("attn.o_proj", layer.self_attn.o_proj)
    with suppress(Exception):
        try_add("attn.o_proj", layer.linear_attn.out_proj)
    with suppress(Exception):
        try_add("attn.o_proj", layer.self_attn.o_b_proj)
    with suppress(Exception):
        try_add("mlp.down_proj", layer.mlp.down_proj)
    with suppress(Exception):
        for expert in layer.mlp.experts:
            try_add("mlp.down_proj", expert.down_proj)
    with suppress(Exception):
        try_add("mlp.down_proj", layer.mlp.shared_experts.down_proj)
    with suppress(Exception):
        try_add("mlp.down_proj", layer.mlp.shared_expert.down_proj)
    with suppress(Exception):
        for expert in layer.block_sparse_moe.experts:
            try_add("mlp.down_proj", expert.w2)
    with suppress(Exception):
        try_add("attn.o_proj", layer.conv.out_proj)
    with suppress(Exception):
        try_add("mlp.down_proj", layer.feed_forward.w2)
    with suppress(Exception):
        try_add("attn.o_proj", layer.self_attn.out_proj)
    with suppress(Exception):
        for expert in layer.feed_forward.experts:
            try_add("mlp.down_proj", expert.w2)
    with suppress(Exception):
        try_add("mlp.down_proj", layer.shared_mlp.output_linear)
    with suppress(Exception):
        for expert in layer.moe.experts:
            try_add("mlp.down_proj", expert.output_linear)

    return modules


def submodule(**children: nn.Module) -> nn.Module:
    module = nn.Module()
    for name, child in children.items():
        module.add_module(name, child)
    return module


def projection() -> nn.Linear:
    # Writes to the residual stream of TinyConfig.
    return nn.Linear(8, 4)


def experts(count: int, name: str) -> nn.ModuleList:
    return nn.ModuleList([submodule(**{name: projection()}) for _ in range(count)])


def fused_experts() -> nn.Module:
    # Experts stored as 3D parameters (e.g. Qwen3.5 MoE and Qwen4-Exp in
    # Transformers 5) contain no projection modules.
    module = nn.Module()
    module.register_parameter("down_proj", nn.Parameter(torch.zeros(2, 4, 8)))
    return module


# Layers of the architectures that the built-in targets exist for. Submodules
# are registered in the same order as in Transformers, which is not always the
# order of the hard-coded lookup.
BUILTIN_LAYOUTS: dict[str, Callable[[], nn.Module]] = {
    "dense": lambda: submodule(
        self_attn=submodule(o_proj=projection()),
        mlp=submodule(down_proj=projection()),
    ),
    "Qwen3 MoE": lambda: submodule(
        self_attn=submodule(o_proj=projection()),
        mlp=submodule(experts=experts(3, "down_proj")),
    ),
    "Qwen3.5 MoE (linear attention)": lambda: submodule(
        linear_attn=submodule(out_proj=projection()),
        mlp=submodule(
            experts=fused_experts(),
            shared_expert=submodule(down_proj=projection()),
        ),
    ),
    # The shared experts are registered before the routed experts here,
    # but they were looked up after them.
    "DeepSeek V4": lambda: submodule(
        self_attn=submodule(o_a_proj=nn.Linear(8, 2), o_b_proj=projection()),
        mlp=submodule(
            shared_experts=submodule(down_proj=projection()),
            experts=experts(3, "down_proj"),
        ),
    ),
    "Qwen4-Exp": lambda: submodule(
        self_attn=submodule(o_proj=projection()),
        mlp=submodule(
            experts=fused_experts(),
            shared_expert=submodule(down_proj=projection()),
        ),
    ),
    "Phi-3.5-MoE": lambda: submodule(
        self_attn=submodule(o_proj=projection()),
        block_sparse_moe=submodule(experts=experts(3, "w2")),
    ),
    "LFM2 (convolution)": lambda: submodule(
        conv=submodule(out_proj=projection()),
        feed_forward=submodule(w2=projection()),
    ),
    # Attention is registered first, but the hard-coded lookup found the
    # feed-forward projection first, so mlp.down_proj is the first component.
    "LFM2 (attention)": lambda: submodule(
        self_attn=submodule(out_proj=projection()),
        feed_forward=submodule(w2=projection()),
    ),
    "LFM2 MoE (attention)": lambda: submodule(
        self_attn=submodule(out_proj=projection()),
        feed_forward=submodule(experts=experts(3, "w2")),
    ),
    "Granite MoE Hybrid (attention)": lambda: submodule(
        self_attn=submodule(o_proj=projection()),
        shared_mlp=submodule(output_linear=projection()),
        moe=submodule(experts=experts(3, "output_linear")),
    ),
    "Granite MoE Hybrid (Mamba)": lambda: submodule(
        mamba=submodule(out_proj=projection()),
        shared_mlp=submodule(output_linear=projection()),
    ),
}


class DefaultTargetsTest(unittest.TestCase):
    """
    The default targets must select the same modules as the hard-coded lookup
    did, in the same order, because ARA initializes its adapters from a single
    random generator in that order.
    """

    def setUp(self) -> None:
        argv_patch = patch("sys.argv", ["heretic"])
        argv_patch.start()
        self.addCleanup(argv_patch.stop)

    def assert_same_modules(
        self,
        found: dict[str, list[nn.Module]],
        expected: dict[str, list[nn.Module]],
    ) -> None:
        self.assertEqual(list(found), list(expected))
        for component, modules in expected.items():
            self.assertEqual(
                [id(module) for module in found[component]],
                [id(module) for module in modules],
            )

    def test_default_targets_match_hard_coded_lookup(self) -> None:
        for name, create_layer in BUILTIN_LAYOUTS.items():
            with self.subTest(layout=name):
                layer = create_layer()
                model = make_model([layer], default_layer_module_targets())

                self.assert_same_modules(
                    model.get_layer_modules(0),
                    get_layer_modules_before_configuration(layer),
                )

    def test_default_targets_match_hard_coded_lookup_with_adapters(self) -> None:
        # ARA modifies the model after LoRA adapters have been added.
        for name, create_layer in BUILTIN_LAYOUTS.items():
            with self.subTest(layout=name):
                base_model = TinyModel(TinyConfig())
                base_model.model.layers = nn.ModuleList([create_layer()])
                module_names = {
                    id(module): module_name
                    for module_name, module in base_model.named_modules()
                }
                target_modules = [
                    module_names[id(module)]
                    for modules in get_layer_modules_before_configuration(
                        base_model.model.layers[0]
                    ).values()
                    for module in modules
                ]

                model = Model.__new__(Model)
                model.settings = Settings.model_construct(
                    model="test/model",
                    layer_module_targets=default_layer_module_targets(),
                )
                model.model = get_peft_model(
                    base_model,
                    LoraConfig(r=2, lora_alpha=2, target_modules=target_modules),
                )

                found = model.get_layer_modules(0)

                self.assert_same_modules(
                    found,
                    get_layer_modules_before_configuration(model.get_layers()[0]),
                )
                for modules in found.values():
                    for module in modules:
                        self.assertIsInstance(module, BaseTunerLayer)

    def test_default_configuration_file_lists_default_targets(self) -> None:
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("HERETIC_")
        }
        environment["HERETIC_CONFIG_FILE"] = str(
            Path(__file__).parent.parent / "config.default.toml"
        )

        with patch.dict(os.environ, environment, clear=True):
            settings = Settings(model="test/model")

        self.assertIn("layer_module_targets", settings.model_fields_set)
        self.assertEqual(
            settings.layer_module_targets,
            default_layer_module_targets(),
        )

    def test_builtin_targets_come_before_other_targets(self) -> None:
        layer = submodule(
            self_attn=submodule(o_proj=projection(), extra_proj=projection()),
            mlp=submodule(down_proj=projection()),
        )
        model = make_model(
            [layer],
            {
                "mlp.down_proj": ["mlp.down_proj"],
                "attn.o_proj": ["self_attn.extra_proj", "self_attn.o_proj"],
            },
        )

        found = model.get_layer_modules(0)

        self.assertEqual(list(found), ["attn.o_proj", "mlp.down_proj"])
        self.assertEqual(
            [id(module) for module in found["attn.o_proj"]],
            [
                id(layer.get_submodule("self_attn.o_proj")),
                id(layer.get_submodule("self_attn.extra_proj")),
            ],
        )


if __name__ == "__main__":
    unittest.main()
