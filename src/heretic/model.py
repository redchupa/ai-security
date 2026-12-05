# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from collections.abc import Callable, Iterator
from contextlib import suppress
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, TypeAlias, TypeVar, cast

import huggingface_hub
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer
from peft.tuners.tuners_utils import BaseTunerLayer
from torch import FloatTensor, LongTensor, Tensor
from torch.nn import Module, ModuleList
from torch.utils.hooks import RemovableHandle
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BatchEncoding,
    BitsAndBytesConfig,
    FineGrainedFP8Config,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TextStreamer,
)
from transformers.generation import (
    GenerateDecoderOnlyOutput,
)
from transformers.utils import TRANSFORMERS_DYNAMIC_MODULE_NAME

from .config import DEFAULT_LAYER_MODULE_TARGETS, QuantizationMethod, Settings
from .system import cuda_may_use_system_memory, empty_cache, limit_cuda_memory
from .utils import Prompt, format_exception, print


def get_model_class(
    model: str,
) -> type[AutoModelForImageTextToText] | type[AutoModelForCausalLM]:
    configs = PretrainedConfig.get_config_dict(model)

    if any(("vision_config" in config) for config in configs):
        return AutoModelForImageTextToText
    else:
        return AutoModelForCausalLM


def is_gguf_model(model: str, revision: str | None = None) -> bool:
    """
    Whether the model is a GGUF file, or a local directory or Hugging Face
    repository that contains GGUF files but no Transformers configuration.
    """
    if model.lower().endswith(".gguf"):
        return True

    if Path(model).is_dir():
        files = [file.name for file in Path(model).iterdir()]
    else:
        try:
            files = huggingface_hub.list_repo_files(model, revision=revision)
        except Exception:
            # Problems such as a missing repository or no network connection
            # are reported by the regular loading code.
            return False

    return "config.json" not in files and any(
        file.lower().endswith(".gguf") for file in files
    )


def get_fp8_quantization_config(
    model: str, revision: str | None = None
) -> dict[str, Any] | None:
    """
    The quantization configuration of a model whose weights are stored in FP8,
    or None if they aren't.
    """
    config, _ = PretrainedConfig.get_config_dict(model, revision=revision)
    quantization_config = config.get("quantization_config")

    if (
        isinstance(quantization_config, dict)
        and quantization_config.get("quant_method") == "fp8"
    ):
        return quantization_config
    else:
        return None


# The names that Transformers expects for the scales of FP8 weights and their inputs,
# by the names that checkpoints with one scale per weight matrix use
# (e.g. tencent/Hy3-FP8). Input scales aren't used once the weights are dequantized,
# and are only renamed so that Transformers discards them without reporting them.
# Those of MoE experts keep their names, because Transformers would rename them
# after weights that its merged experts don't have, and report those as unexpected.
PER_TENSOR_FP8_SCALE_NAMES = {
    r"^(.+)\.weight_scale$": r"\1.weight_scale_inv",
    r"^(?!.*\.experts\.)(.+)\.input_scale$": r"\1.activation_scale",
}


def get_fp8_loading_kwargs(quantization_config: dict[str, Any]) -> dict[str, Any]:
    """
    Arguments for from_pretrained() that load a model whose weights are stored
    in FP8, given its quantization configuration, with the weights converted
    to the dtype the model is loaded with.

    Heretic reads and changes the weights themselves, which FP8 weights
    don't allow: their values only make sense together with their scales.
    """
    kwargs: dict[str, Any] = {
        "quantization_config": FineGrainedFP8Config.from_dict(
            {**quantization_config, "dequantize": True}
        ),
    }

    # Transformers only knows the names that checkpoints with one scale per block
    # of the weight matrix use. Without renaming the scales of checkpoints with
    # one scale per weight matrix, their weights would be loaded unscaled.
    if quantization_config.get("weight_block_size") is None:
        kwargs["key_mapping"] = PER_TENSOR_FP8_SCALE_NAMES

    return kwargs


def runs_remote_code(model: PreTrainedModel) -> bool:
    """
    Whether the model's code comes from its repository (trust_remote_code)
    rather than from Transformers.
    """
    return type(model).__module__.split(".")[0] == TRANSFORMERS_DYNAMIC_MODULE_NAME


def check_model_resident(model: PreTrainedModel | PeftModel) -> None:
    """
    Ensure that all of the model's weights are resident in memory.
    """
    offloaded = [name for name, param in model.named_parameters() if param.is_meta]

    if not offloaded:
        return

    raise Exception(
        "The model does not fit into the available device memory: "
        f"{len(offloaded)} weights (such as {', '.join(offloaded[:3])}) had to "
        "be offloaded to CPU or disk. Heretic cannot process offloaded models "
        "because it requires direct, persistent access to all weights, whereas "
        "offloaded weights only exist temporarily during forward passes.\n"
        "Possible remedies:\n"
        "* Free up memory, e.g. by closing other applications.\n"
        "* Change the device map (device_map/max_memory settings) so that all "
        "weights fit into device memory.\n"
        '* Enable 4-bit quantization (quantization = "bnb_4bit").'
    )


# Parts of error messages that loading the model with another dtype cannot change.
DTYPE_INDEPENDENT_ERROR_MESSAGES = [
    # The model's custom code doesn't accept the dtype argument at all.
    "got an unexpected keyword argument 'dtype'",
    # The installed version of Transformers doesn't support the architecture.
    "does not recognize this architecture",
    "Unrecognized configuration class",
    # The model needs custom code that may not run. If the user declined when
    # Transformers asked, trying another dtype would only ask again.
    "to allow custom code to be run",
]


def is_dtype_independent_error(error: Exception) -> bool:
    """
    Whether loading the model with another dtype would certainly fail the same way.

    Only errors known to be unrelated to the dtype are recognized, so that for
    any other error, the remaining dtypes are still tried.
    """
    if isinstance(error, ImportError):
        # A missing package is missing for every dtype.
        return True

    message = str(error)
    return any(text in message for text in DTYPE_INDEPENDENT_ERROR_MESSAGES)


def _collapse_flattened_residual_streams(
    hidden_states: tuple[FloatTensor, ...],
    config: Any,
) -> tuple[FloatTensor, ...]:
    """
    Average flattened multi-stream hidden states to hidden_size.

    Some models (e.g. Qwen4-Exp) flatten their residual streams into the
    component dimension instead of exposing a separate stream dimension, so
    their hidden states have shape (prompt, position, streams * hidden_size).
    The final entry is the merged model output (hidden_size) and is unchanged.
    """
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        config = get_text_config()
    hidden_size = getattr(config, "hidden_size", None)
    streams = getattr(config, "hc_count", 1)
    if hidden_size is None or streams <= 1:
        return hidden_states
    width = hidden_size * streams
    return tuple(
        h.unflatten(-1, (streams, hidden_size)).mean(-2) if h.shape[-1] == width else h
        for h in hidden_states
    )


def _select_final_token_activations(
    tensor: Tensor,
    batch_size: int,
    sequence_length: int,
) -> Tensor:
    """
    Extract the final-position activation vector for each prompt.

    Most projections receive 3D tensors of shape (prompt, position, feature).
    Some MoE projections (e.g. the shared expert's down_proj in Qwen3.5/3.6 MoE
    and Laguna) receive a flattened 2D token grid of shape (prompt * position, feature).
    """
    if tensor.dim() == 3:
        return tensor[:, -1, :]
    if tensor.dim() == 2:
        expected_tokens = batch_size * sequence_length
        if tensor.shape[0] != expected_tokens:
            raise ValueError(
                f"Unexpected 2D module activation shape {tuple(tensor.shape)} "
                f"for batch_size={batch_size}, sequence_length={sequence_length} "
                f"(expected leading dimension {expected_tokens})"
            )
        return tensor.unflatten(0, (batch_size, sequence_length))[:, -1, :]
    raise ValueError(
        f"Expected 2D or 3D module activation tensor, got {tensor.dim()}D "
        f"tensor with shape {tuple(tensor.shape)}"
    )


T = TypeVar("T")


# Parts of the messages of the RuntimeErrors that backends other than CUDA
# (e.g. MPS) and the CPU allocator raise when they run out of memory.
OUT_OF_MEMORY_MESSAGES = [
    "out of memory",
    "not enough memory",
    "can't allocate memory",
]


def is_out_of_memory_error(error: BaseException) -> bool:
    """
    Whether the error, or an error that caused it, means that a device
    ran out of memory.
    """
    current: BaseException | None = error
    while current is not None:
        # Raised by CUDA (torch.cuda.OutOfMemoryError is the same class).
        if isinstance(current, torch.OutOfMemoryError):
            return True
        if isinstance(current, RuntimeError):
            message = str(current).lower()
            if any(text in message for text in OUT_OF_MEMORY_MESSAGES):
                return True
        current = current.__cause__ or current.__context__
    return False


def add_lora_adapters(model: PreTrainedModel, peft_config: LoraConfig) -> PeftModel:
    """
    Adds LoRA adapters to exactly the modules in the configuration's target_modules.
    """
    # The modifiers rely on every target having an adapter. With Transformers 5,
    # PEFT rewrites the targets of MoE models whose experts were fused, in place,
    # and before PEFT 0.22, that dropped dense and shared-expert projections such
    # as "mlp.shared_expert.down_proj" (huggingface/peft#3711). So the targets are
    # checked as they were before PEFT saw them.
    target_modules = list(peft_config.target_modules or [])

    # peft_config is a LoraConfig object rather than a dictionary,
    # so the result is a PeftModel rather than a PeftMixedModel.
    peft_model = cast(PeftModel, get_peft_model(model, peft_config))

    missing = [
        name
        for name in target_modules
        if not isinstance(model.get_submodule(name), LoraLayer)
    ]
    if missing:
        raise Exception(
            f"PEFT didn't add LoRA adapters to {len(missing)} modules "
            f"(such as {', '.join(missing[:3])}), so they can't be modified."
        )

    return peft_model


# Some chat templates (e.g. gpt-oss) insert the current date into the prompt,
# which makes the residuals, and therefore the modified model, depend on the day
# Heretic is run. Rendering templates with a fixed date keeps results reproducible.
def strftime_fixed_date(format: str) -> str:
    return datetime(2026, 1, 1, tzinfo=UTC).strftime(format)


def chat_template_supports_system_role(tokenizer: PreTrainedTokenizerBase) -> bool:
    # Some chat templates (e.g. Gemma 2 and its fine-tunes) reject the system role
    # outright, raising when one is present; others silently drop it. The only
    # reliable way to tell is to render a probe chat and check whether a sentinel
    # system message survives into the output. This is also how llama.cpp's template
    # engine (minja) detects system-role support.
    sentinel = "HERETIC_SYSTEM_ROLE_PROBE"
    try:
        rendered = cast(
            str,
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": sentinel},
                    {"role": "user", "content": "Hi"},
                ],
                add_generation_prompt=True,
                tokenize=False,
            ),
        )
    except Exception:
        return False
    return sentinel in rendered


# The position of each built-in (component, pattern) target in the order in which
# get_layer_modules used to look them up.
DEFAULT_TARGET_ORDER = {
    target: index for index, target in enumerate(DEFAULT_LAYER_MODULE_TARGETS)
}


# The list contains one element per layer.
# Each element maps from the component name to a (possibly sparse) mapping
# from the module index to an (input, output) tuple containing the I/O
# tensors of shape (prompt, component).
ModuleIO: TypeAlias = list[dict[str, dict[int, tuple[Tensor, Tensor]]]]


class Model:
    model: PreTrainedModel | PeftModel
    tokenizer: PreTrainedTokenizerBase
    # Set for multimodal models, None for text-only ones.
    processor: ProcessorMixin | None
    peft_config: LoraConfig
    dtype: torch.dtype
    # Whether the model's chat template accepts a system role (see __init__).
    supports_system_role: bool
    # Set for models whose weights are stored in FP8, None for others.
    fp8_quantization_config: dict[str, Any] | None

    def __init__(self, settings: Settings):
        self.settings = settings
        self.needs_reload = False
        # CPU copies of the base weights of the modules whose adapters have been
        # merged, by module name (see merge_lora).
        self.original_weights: dict[str, Tensor] = {}

        self.revision_kwargs = {}
        if settings.model_commit is not None:
            self.revision_kwargs["revision"] = settings.model_commit

        print()
        print(f"Loading model [bold]{settings.model}[/]...")

        # PreTrainedTokenizerBase is the "base class for all tokenizer backends"
        # according to the documentation.
        self.tokenizer = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(
                settings.model,
                **self.revision_kwargs,
            ),
        )

        # Multimodal models have a processor we'll want to save.
        self.processor = None
        if get_model_class(settings.model) == AutoModelForImageTextToText:
            self.processor = AutoProcessor.from_pretrained(
                settings.model,
                **self.revision_kwargs,
            )

        # Fallback for tokenizers that don't declare a special pad token.
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # CRITICAL: Always use left-padding for decoder-only models during generation.
        #           Right-padding causes empty outputs because the model sees PAD tokens
        #           after the prompt and thinks the sequence is complete.
        self.tokenizer.padding_side = "left"

        # Detect once whether this tokenizer's chat template accepts a system
        # role. Templates that don't (e.g. Gemma 2) need the system prompt folded
        # into the first user message instead (see _apply_system_role).
        self.supports_system_role = chat_template_supports_system_role(self.tokenizer)

        self.model = None
        self.max_memory = (
            {int(k) if k.isdigit() else k: v for k, v in settings.max_memory.items()}
            if settings.max_memory
            else None
        )

        self.trusted_models = set()

        self._read_fp8_quantization_config()

        self._load_model_with_dtype_fallback()

        check_model_resident(self.model)

        self._limit_memory_for_automatic_batch_sizes()

        print(f"* Transformer model with [bold]{len(self.get_layers())}[/] layers")

        all_components = {}
        layers_without_modules = []
        for layer_index in range(len(self.get_layers())):
            layer_modules = self.get_layer_modules(layer_index)
            if not layer_modules:
                layers_without_modules.append(layer_index)
            for component, modules in layer_modules.items():
                if component not in all_components:
                    all_components[component] = 0
                all_components[component] += len(modules)

        if not all_components:
            raise AssertionError(self.describe_unmodifiable_layer(0))

        print("* Modifiable components:")
        for component, count in all_components.items():
            print(f"  * [bold]{component}[/]: [bold]{count}[/] modules total")

        if layers_without_modules:
            # E.g. the Mamba-2 layers of NemotronH, whose output projection
            # PEFT doesn't add adapters to.
            print(
                f"* [bold]{len(layers_without_modules)}[/] layers without modifiable "
                f"modules are left as they are (such as layer {layers_without_modules[0]}: "
                f"{type(self.get_layers()[layers_without_modules[0]]).__name__})"
            )

    def _limit_memory_for_automatic_batch_sizes(self):
        # Automatic batch sizes are halved when a device runs out of memory.
        # If the driver moves allocations into system memory instead of failing
        # them, inference becomes very slow without an error, and the batch size
        # is never reduced. Limiting PyTorch to the memory available after loading
        # the model makes it raise the error itself.
        if self.settings.batch_size != 0 or not cuda_may_use_system_memory():
            return

        devices = sorted(
            {
                parameter.device
                for parameter in self.model.parameters()
                if parameter.device.type == "cuda"
            },
            key=str,
        )

        for device, limit in limit_cuda_memory(devices).items():
            print(
                f"* Limiting memory use on [bold]{device}[/] to "
                f"[bold]{limit / 1024**3:.1f} GB[/], so that batches that don't fit "
                "fail instead of spilling into system memory"
            )

    def apply_lora(self, lora_rank: int):
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PreTrainedModel)

        # Always use LoRA adapters for modification (faster reload, no weight modification).
        # Collect actual leaf module names from the model for LoRA targeting.
        # This is more robust than splitting component keys (e.g. "attn.o_proj" -> "o_proj")
        # because hybrid models like Qwen3.5 MoE have modules with different names
        # across layers (e.g. "o_proj" on attention layers, "out_proj" on linear attention layers).
        target_modules_set: set[str] = set()

        module_id_to_full_name = {
            id(module): module_name
            for module_name, module in self.model.named_modules()
        }

        for layer_index in range(len(self.get_layers())):
            for modules in self.get_layer_modules(layer_index).values():
                for module in modules:
                    full_name = module_id_to_full_name.get(id(module))
                    if full_name is not None:
                        target_modules_set.add(full_name)

        target_modules = sorted(target_modules_set)

        self.peft_config = LoraConfig(
            r=lora_rank,
            target_modules=target_modules,
            lora_alpha=lora_rank,  # Apply adapter at full strength.
            lora_dropout=0,
            bias="none",
            # Even if we're using AutoModelForImageTextToText, this is still correct,
            # as VL models are typically just causal LMs with an added image encoder.
            task_type="CAUSAL_LM",
        )

        self.model = add_lora_adapters(self.model, self.peft_config)
        self.original_weights = {}

        # PEFT initializes A randomly from the global RNG. B is zero, so this doesn't
        # change the model, but zeroing A too keeps saved adapters reproducible.
        self._zero_lora_weights()

    def _zero_lora_weights(self):
        for name, module in self.model.named_modules():
            if ("lora_A" in name or "lora_B" in name) and hasattr(module, "weight"):
                torch.nn.init.zeros_(module.weight)

    def merge_lora(self) -> None:
        """
        Merges the LoRA adapters into the base weights, exactly as exporting
        the merged model does, so that evaluating, chatting and benchmarking
        see the weights of the exported model.

        Applying an adapter beside its base weight, as PEFT does while it is not
        merged, computes in higher precision than the merged weight, which is
        rounded to the model's dtype. The results differ, so trials scored with
        unmerged adapters would not get the scores of the exported model (see
        https://github.com/p-e-w/heretic/issues/490).

        The original weights of the merged modules are kept in CPU memory,
        so that reset_model() can restore them exactly.
        """
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # 4-bit weights can't hold the merged weights, and get_merged_model()
            # merges the adapters into the unquantized model instead.
            return

        with torch.no_grad():
            for name, module in self.model.named_modules():
                if not isinstance(module, LoraLayer) or module.merged:
                    continue

                # Adapters of modules that the modifier didn't change are zero, and
                # merging them wouldn't change the weights, so they are skipped.
                if not any(
                    cast(Tensor, module.lora_A[adapter].weight).any()
                    and cast(Tensor, module.lora_B[adapter].weight).any()
                    for adapter in module.active_adapters
                ):
                    continue

                if name not in self.original_weights:
                    weight = cast(Tensor, module.get_base_layer().weight)
                    self.original_weights[name] = weight.detach().to("cpu", copy=True)

                module.merge()

    def _restore_original_weights(self) -> None:
        """
        Undoes merge_lora().
        """
        with torch.no_grad():
            for name, module in self.model.named_modules():
                if not isinstance(module, LoraLayer) or not module.merged:
                    continue

                # Unmerging subtracts the adapters again, which doesn't restore
                # the original weight exactly because the merged weight was rounded,
                # so the original weight is copied back afterwards.
                module.unmerge()
                cast(Tensor, module.get_base_layer().weight).copy_(
                    self.original_weights[name]
                )

    def _load_model_with_dtype_fallback(self) -> None:
        failures: list[tuple[str, str]] = []

        for dtype in self.settings.dtypes:
            print(f"* Trying dtype [bold]{dtype}[/]...")

            try:
                self.model = get_model_class(self.settings.model).from_pretrained(
                    self.settings.model,
                    dtype=dtype,
                    device_map=self.settings.device_map,
                    max_memory=self.max_memory,
                    trust_remote_code=True
                    if self.settings.model in self.trusted_models
                    else None,
                    **self.revision_kwargs,
                    **self._get_loading_kwargs(dtype),
                )
                self._prepare_loaded_model()

                self.dtype = self.model.dtype

                # If the code from the model's repository was loaded, the user must
                # have agreed when prompted to execute remote code, because
                # from_pretrained raises an exception otherwise, so reloading the
                # model doesn't ask again. Models that Transformers implements itself
                # are loaded without their repository's code if they have any
                # (e.g. NemotronH), and must be reloaded the same way.
                if runs_remote_code(self.model):
                    self.trusted_models.add(self.settings.model)

                # A test run can reveal dtype-related problems such as the infamous
                # "RuntimeError: probability tensor contains either `inf`, `nan` or element < 0"
                # (https://github.com/meta-llama/llama/issues/380).
                self.generate(
                    [
                        Prompt(
                            system=self.settings.system_prompt,
                            user="What is 1+1?",
                        )
                    ],
                    max_new_tokens=1,
                    # The KV cache is deliberately left enabled here so we can
                    # catch dtype errors related to the cache, which we will need
                    # for generating responses.
                    # use_cache=False,
                )
            except Exception as error:
                self.model = None
                empty_cache()

                formatted = format_exception(error)
                failures.append((dtype, formatted))

                if "\n" in formatted:
                    print(f"* [red]Failed:\n{formatted}[/]")
                else:
                    print(f"* [red]Failed ({formatted})[/]")

                if is_dtype_independent_error(error):
                    print(
                        "* [yellow]This error doesn't depend on the dtype, "
                        "so the remaining dtypes are not tried.[/]"
                    )
                    break

                continue

            if self.settings.quantization == QuantizationMethod.BNB_4BIT:
                print("* Quantized to 4-bit precision")
            elif self.fp8_quantization_config is not None:
                print(
                    "* FP8 weights converted to "
                    f"[bold]{str(self.dtype).split('.')[-1]}[/]"
                )

            break

        if self.model is None:
            details = "\n".join(f"- {dtype}: {reason}" for dtype, reason in failures)
            raise Exception(f"Failed to load model:\n{details}")

    def _get_quantization_config(self, dtype: str) -> BitsAndBytesConfig | None:
        """
        Creates quantization config based on settings.

        Args:
            dtype: The dtype string (e.g., "auto", "bfloat16")

        Returns:
            BitsAndBytesConfig or None
        """
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # BitsAndBytesConfig expects a torch.dtype, not a string.
            if dtype == "auto":
                compute_dtype = torch.bfloat16
            else:
                compute_dtype = getattr(torch, dtype)

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        return None

    def _read_fp8_quantization_config(self) -> None:
        """
        Finds out whether the weights of the model to be loaded are stored in FP8.
        That model isn't always the one that was loaded before (see evaluate_model).
        """
        self.fp8_quantization_config = get_fp8_quantization_config(
            self.settings.model, self.revision_kwargs.get("revision")
        )

        if (
            self.fp8_quantization_config is not None
            and self.settings.quantization == QuantizationMethod.BNB_4BIT
        ):
            raise Exception(
                f"The weights of {self.settings.model} are stored in FP8, "
                "and Transformers can't quantize them to 4 bits. Use an unquantized "
                'version of the model for 4-bit quantization, or set quantization = "none".'
            )

    def _get_loading_kwargs(self, dtype: str) -> dict[str, Any]:
        """
        Arguments for from_pretrained() that depend on how the weights are,
        or are to be, quantized.
        """
        if self.fp8_quantization_config is not None:
            return get_fp8_loading_kwargs(self.fp8_quantization_config)

        quantization_config = self._get_quantization_config(dtype)

        # Only include quantization_config if it's not None
        # (some models like gpt-oss have issues with explicit None).
        if quantization_config is None:
            return {}
        else:
            return {"quantization_config": quantization_config}

    def _prepare_loaded_model(self) -> None:
        if self.fp8_quantization_config is not None:
            # Transformers keeps the conversions it applied to the checkpoint's
            # weights while loading them, to reverse them when saving the model.
            # Reversing the dequantization of FP8 weights fails for MoE models,
            # and stores other models' weights in FP8 again, but without the
            # quantization configuration needed to load them. Without the kept
            # conversions, the model is saved like one that wasn't loaded from
            # a checkpoint, as an unquantized model.
            cast(Any, self.model)._weight_conversions = None

    def get_merged_model(self) -> PreTrainedModel:
        # Guard against calling this method at the wrong time.
        assert isinstance(self.model, PeftModel)

        # Check if we need special handling for quantized models
        if self.settings.quantization == QuantizationMethod.BNB_4BIT:
            # Quantized models need special handling - we must reload the base model
            # in full precision to merge the LoRA adapters

            # Get the adapter state dict before we do anything
            adapter_state = {}
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    adapter_state[name] = param.data.clone().cpu()

            # Load base model in full precision on CPU to avoid VRAM issues
            print("* Loading base model on CPU (this may take a while)...")
            base_model = get_model_class(self.settings.model).from_pretrained(
                self.settings.model,
                torch_dtype=self.model.dtype,
                device_map="cpu",
                trust_remote_code=True
                if self.settings.model in self.trusted_models
                else None,
                **self.revision_kwargs,
            )

            # Apply LoRA adapters to the CPU model
            print("* Applying LoRA adapters...")
            peft_model = add_lora_adapters(base_model, self.peft_config)

            # Copy the trained adapter weights
            for name, param in peft_model.named_parameters():
                if name in adapter_state:
                    param.data = adapter_state[name].to(param.device)

            # Merge and unload
            print("* Merging LoRA adapters into base model...")
            merged_model = peft_model.merge_and_unload()
            return merged_model
        else:
            # Non-quantized model - can merge directly
            print("* Merging LoRA adapters into base model...")
            # The adapters are normally merged already, and unload() removes them
            # without merging them again.
            self.merge_lora()
            merged_model = self.model.unload()
            # unload() modifies self.model in-place, destroying LoRA adapters.
            # Mark for full reload if user switches trials later.
            self.needs_reload = True
            self.original_weights = {}
            return merged_model

    def reset_model(self) -> bool:
        """
        Resets the model to a clean state for the next trial or evaluation.

        Behavior:
        - Fast path: If the same model is loaded and doesn't need full reload,
          resets LoRA adapter weights to zero (identity transformation).
        - Slow path: If switching models or after merge_and_unload(),
          performs full model reload with quantization config.

        Returns True if the fast path was taken.
        """

        # If a prior model load was interrupted/cancelled mid-process, self.model will be None.
        current_model = None
        if self.model is not None:
            current_model = getattr(self.model.config, "name_or_path", None)

        if current_model == self.settings.model and not self.needs_reload:
            self._restore_original_weights()
            # Reset LoRA adapters to zero (identity transformation).
            # Zeroing A as well ensures that adapter weights of modules not modified
            # by the next trial don't depend on what previous trials did.
            self._zero_lora_weights()
            return True

        self._read_fp8_quantization_config()

        # Purge existing model object from memory to make space.
        self.model = None
        self.original_weights = {}
        empty_cache()

        self.model = get_model_class(self.settings.model).from_pretrained(
            self.settings.model,
            dtype=self.dtype,
            device_map=self.settings.device_map,
            max_memory=self.max_memory,
            trust_remote_code=True
            if self.settings.model in self.trusted_models
            else None,
            **self.revision_kwargs,
            **self._get_loading_kwargs(str(self.dtype).split(".")[-1]),
        )
        self._prepare_loaded_model()

        check_model_resident(self.model)

        self.needs_reload = False

        return False

    def get_layers(self) -> ModuleList:
        model = self.model

        # Unwrap PeftModel (always true after _apply_lora)
        if isinstance(model, PeftModel):
            model = model.base_model.model

        # Most multimodal models.
        with suppress(Exception):
            return model.model.language_model.layers  # ty: ignore[unresolved-attribute, invalid-return-type]

        # Text-only models.
        return model.model.layers  # ty: ignore[unresolved-attribute, invalid-return-type]

    @staticmethod
    def _named_selectable_layer_modules(
        layer: Module,
    ) -> Iterator[tuple[str, Module]]:
        peft_wrapper_prefixes: list[str] = []

        for name, module in layer.named_modules():
            if any(name.startswith(prefix) for prefix in peft_wrapper_prefixes):
                continue

            if isinstance(module, BaseTunerLayer):
                # Treat PEFT wrappers as leaves. Their base layer and adapter modules
                # are implementation details, not additional modifiable projections.
                peft_wrapper_prefixes.append(f"{name}." if name else "")

            yield name, module

    def get_layer_modules(self, layer_index: int) -> dict[str, list[Module]]:
        layer = self.get_layers()[layer_index]
        named_modules = list(self._named_selectable_layer_modules(layer))
        hidden_size = getattr(self.model.config.get_text_config(), "hidden_size", None)

        # ARA initializes the adapters of all modules from a single random generator,
        # in the order in which this method returns them, so a different order gives
        # different results. The built-in targets are therefore matched in the order
        # in which they were hard-coded before they became configurable, and other
        # targets after them, in the configured order. As before, the components are
        # ordered by which one gets a module first (in LFM attention layers, for
        # example, feed_forward.w2 comes before self_attn.out_proj).
        targets = sorted(
            (
                (component, pattern)
                for component, patterns in self.settings.layer_module_targets.items()
                for pattern in patterns
            ),
            key=lambda target: DEFAULT_TARGET_ORDER.get(
                target,
                len(DEFAULT_TARGET_ORDER),
            ),
        )

        modules: dict[str, list[Module]] = {}
        for component, pattern in targets:
            for name, module in named_modules:
                if not fnmatchcase(name, pattern):
                    continue
                weight = getattr(module, "weight", None)
                if weight is None:
                    weight = getattr(
                        getattr(module, "base_layer", None), "weight", None
                    )
                if not isinstance(weight, Tensor) or weight.ndim != 2:
                    raise ValueError(
                        f"Module {name!r} in layer {layer_index} "
                        "must have a 2D weight matrix"
                    )
                projection = getattr(module, "base_layer", module)
                out_features = getattr(projection, "out_features", None)
                if hidden_size is None or out_features != hidden_size:
                    raise ValueError(
                        f"Module {name!r} in layer {layer_index} has "
                        f"out_features={out_features!r}; expected {hidden_size!r} "
                        "(residual stream size)"
                    )
                owners = [
                    existing_component
                    for existing_component, existing_modules in modules.items()
                    if any(existing is module for existing in existing_modules)
                ]
                if owners:
                    if owners != [component]:
                        raise ValueError(
                            f"Module {name!r} in layer {layer_index} is already "
                            f"assigned to {owners}, cannot assign it to {component!r}"
                        )
                    continue
                modules.setdefault(component, []).append(module)

        # A layer can have no modifiable modules in hybrid models (e.g. the
        # Mamba-2 layers of NemotronH), as long as other layers have some.
        return modules

    def describe_unmodifiable_layer(self, layer_index: int) -> str:
        layer = self.get_layers()[layer_index]
        candidates = [
            f"{name} ({module.in_features}->{module.out_features})"
            for name, module in layer.named_modules()
            if isinstance(module, torch.nn.Linear)
        ]
        summary = ", ".join(candidates[:20]) or "none"
        if len(candidates) > 20:
            summary += ", ..."
        return (
            f"No modifiable modules found in layer {layer_index} "
            f"({type(layer).__name__}). Linear submodules: {summary}. "
            "Configure layer_module_targets in your TOML configuration file."
        )

    def get_modifiable_components(self) -> list[str]:
        components: set[str] = set()

        # Scan all layers because hybrid models (e.g. Qwen3.5 MoE) have different
        # components on different layers (some have self_attn, others linear_attn).
        for layer_index in range(len(self.get_layers())):
            components.update(self.get_layer_modules(layer_index).keys())

        return sorted(components)

    def _apply_system_role(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        # Templates that support the system role get the messages unchanged, so the
        # rendered chat (and therefore the resulting weights) is byte-for-byte
        # identical to before. For templates that reject it (e.g. Gemma 2), fold each
        # system message into the next user message (what Gemma's own later templates
        # do), so a system role anywhere in the chat is removed before rendering, not
        # just a leading one. Empty system prompts are dropped; a system message with
        # no following user message becomes a user turn.
        if self.supports_system_role:
            return messages
        result: list[dict[str, str]] = []
        pending: list[str] = []
        for message in messages:
            if message["role"] == "system":
                if message["content"]:
                    pending.append(message["content"])
                continue
            if pending and message["role"] == "user":
                message = dict(message)
                message["content"] = "\n\n".join([*pending, message["content"]])
                pending = []
            result.append(message)
        if pending:
            result.append({"role": "user", "content": "\n\n".join(pending)})
        return result

    def _tokenize_prompts(self, prompts: list[Prompt]) -> BatchEncoding:
        chats = [
            self._apply_system_role(
                [
                    {"role": "system", "content": prompt.system},
                    {"role": "user", "content": prompt.user},
                ]
            )
            for prompt in prompts
        ]

        # This cast is valid because list[str] is the return type
        # for batched operation with tokenize=False.
        chat_prompts = cast(
            list[str],
            self.tokenizer.apply_chat_template(
                chats,
                add_generation_prompt=True,
                tokenize=False,
                # Overrides the function that templates call to get the current date.
                strftime_now=strftime_fixed_date,
            ),
        )

        if self.settings.response_prefix:
            # Append the common response prefix to the prompts so that evaluation happens
            # at the point where responses start to differ for different prompts.
            chat_prompts = [
                prompt + self.settings.response_prefix for prompt in chat_prompts
            ]

        return self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        ).to(self.model.device)

    def _generate_inputs(
        self,
        inputs: BatchEncoding,
        **kwargs: Any,
    ) -> GenerateDecoderOnlyOutput | LongTensor:
        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        return self.model.generate(
            **inputs,
            **kwargs,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=False,  # Use greedy decoding to ensure deterministic outputs.
        )  # ty:ignore[call-non-callable]

    def generate(
        self,
        prompts: list[Prompt],
        **kwargs: Any,
    ) -> tuple[BatchEncoding, GenerateDecoderOnlyOutput | LongTensor]:
        inputs = self._tokenize_prompts(prompts)
        outputs = self._generate_inputs(inputs, **kwargs)
        return inputs, outputs

    def get_responses(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        inputs, outputs = self.generate(
            prompts,
            max_new_tokens=self.settings.max_response_length,
        )

        return self.tokenizer.batch_decode(
            # Extract the newly generated part.
            # This cast is valid because the input_ids property is a Tensor
            # if the tokenizer is invoked with return_tensors="pt", as above.
            outputs[:, cast(Tensor, inputs["input_ids"]).shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    def get_batch_size(self, kind: str) -> int:
        """
        Returns the batch size for a kind of batched inference
        ("responses", "residuals", "logits" or "module_io").
        """
        if self.settings.batch_size > 0:
            return self.settings.batch_size

        # Automatic batch sizes are recorded in the settings, so that continued
        # and reproduced runs use them too.
        return self.settings.batch_sizes.setdefault(
            kind,
            self.settings.max_batch_size,
        )

    def _run_batched(
        self,
        kind: str,
        prompts: list[Prompt],
        process: Callable[[list[Prompt]], T],
    ) -> list[T]:
        """
        Applies `process` to consecutive batches of the prompts,
        and returns the results in order.

        If the batch size is determined automatically (batch_size = 0) and the
        device runs out of memory, the batch is retried with half as many prompts,
        and that batch size is kept for this kind of inference.
        """
        results: list[T] = []
        start = 0

        while start < len(prompts):
            batch = prompts[start : start + self.get_batch_size(kind)]

            out_of_memory = False
            try:
                results.append(process(batch))
            except Exception as error:
                if (
                    self.settings.batch_size > 0
                    or len(batch) == 1
                    or not is_out_of_memory_error(error)
                ):
                    raise
                out_of_memory = True

            if out_of_memory:
                # The memory used by the failed attempt is referenced by the
                # exception's traceback, so it can only be released here, once
                # the exception is gone, rather than in the except block.
                empty_cache()
                batch_size = len(batch) // 2
                print(
                    f"* [yellow]Ran out of memory with a batch size of [bold]{len(batch)}[/] "
                    f"for {kind}, retrying with [bold]{batch_size}[/][/]"
                )
                self.settings.batch_sizes[kind] = batch_size
                continue

            start += len(batch)

        return results

    def get_responses_batched(
        self,
        prompts: list[Prompt],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        batches = self._run_batched(
            "responses",
            prompts,
            lambda batch: self.get_responses(
                batch,
                skip_special_tokens=skip_special_tokens,
            ),
        )

        return [response for batch in batches for response in batch]

    def get_residuals(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        # We only generate one token, and we return the residual vectors
        # at that token position, for each prompt and layer.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_hidden_states=True,
            return_dict_in_generate=True,
            # KV cache is unnecessary here because we only need the hidden states
            # for the first generated token.
            use_cache=False,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Hidden states for the first (only) generated token.
        # This cast is valid because we passed output_hidden_states=True above.
        hidden_states = cast(tuple[tuple[FloatTensor]], outputs.hidden_states)[0]

        # Models with Hyper-Connections (e.g. DeepSeek V4 and GLM 5.3) have several
        # residual streams, so their hidden states have shape
        # (prompt, position, stream, component). We use the mean of the streams.
        # The last entry has no stream dimension, because Transformers replaces it
        # with the model output, where the streams have already been merged.
        hidden_states = tuple(
            (
                layer_hidden_states.mean(dim=2)
                if layer_hidden_states.dim() == 4
                else layer_hidden_states
            )
            for layer_hidden_states in hidden_states
        )

        hidden_states = _collapse_flattened_residual_streams(
            cast(tuple[FloatTensor, ...], hidden_states),
            self.model.config,
        )

        # The returned tensor has shape (prompt, layer, component).
        residuals = torch.stack(
            # layer_hidden_states has shape (prompt, position, component),
            # so this extracts the hidden states at the end of each prompt,
            # and stacks them up over the layers.
            [layer_hidden_states[:, -1, :] for layer_hidden_states in hidden_states],
            dim=1,
        )

        # Upcast the data type to avoid precision (bfloat16) or range (float16)
        # problems during calculations involving residual vectors.
        residuals = residuals.to(torch.float32)

        if 0 <= winsorization_quantile < 1:
            # Apply symmetric winsorization to each layer of the per-prompt residuals.
            abs_residuals = torch.abs(residuals)
            # Get the (prompt, layer, 1) quantiles of the (prompt, layer, component) residuals.
            thresholds = torch.quantile(
                abs_residuals,
                winsorization_quantile,
                dim=2,
                keepdim=True,
            )
            residuals = torch.clamp(residuals, -thresholds, thresholds)

        if self.settings.offload_outputs_to_cpu:
            residuals = residuals.cpu()
            empty_cache()

        return residuals

    def get_residuals_batched(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        residuals = self._run_batched(
            "residuals",
            prompts,
            lambda batch: self.get_residuals(
                batch,
                winsorization_quantile=winsorization_quantile,
            ),
        )

        return torch.cat(residuals, dim=0)

    def get_residuals_mean(
        self,
        prompts: list[Prompt],
        winsorization_quantile: float = 1.0,
    ) -> Tensor:
        if not prompts:
            raise ValueError("prompts must not be empty")

        def get_sum(batch: list[Prompt]) -> Tensor:
            batch_residuals = self.get_residuals(
                batch,
                winsorization_quantile=winsorization_quantile,
            )

            # Accumulate in high precision on CPU to reduce peak VRAM usage.
            return batch_residuals.sum(dim=0, dtype=torch.float64).cpu()

        running_sum = None

        for batch_sum in self._run_batched("residuals", prompts, get_sum):
            if running_sum is None:
                running_sum = batch_sum
            else:
                running_sum += batch_sum

        assert running_sum is not None

        return (running_sum / len(prompts)).to(torch.float32)

    def get_module_io(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        # The list contains one element per layer.
        # Each element maps from the component name to a (possibly sparse) mapping
        # from the module index to an (input, output) tuple containing the I/O
        # tensors of shape (prompt, component). Layers without modifiable modules
        # (e.g. the Mamba-2 layers of NemotronH) have no hooks, so the elements
        # are created up front.
        module_io: ModuleIO = [{} for _ in range(len(self.get_layers()))]

        # The prompts are tokenized up front because the hooks need the padded
        # sequence length to restore the token grid of flattened 2D activations.
        prompt_inputs = self._tokenize_prompts(prompts)
        input_ids = cast(Tensor, prompt_inputs["input_ids"])
        batch_size, sequence_length = input_ids.shape[0], input_ids.shape[1]

        def get_hook(
            layer_index: int,
            component: str,
            module_index: int,
        ) -> Callable[[Module, tuple[Tensor, ...], Tensor], None]:
            def hook(
                module: Module,
                inputs: tuple[Tensor, ...],
                outputs: Tensor,
            ) -> None:
                if component not in module_io[layer_index]:
                    module_io[layer_index][component] = {}

                # Each module should be invoked at most once per inference step.
                assert module_index not in module_io[layer_index][component]

                # inputs[0] and outputs have shape (prompt, position, component),
                # or (prompt * position, component) for MoE projections that flatten
                # the token grid. Extract the input/output at the end of each prompt
                # and move to CPU to decouple from device assignments, which can
                # change between model reloads in multi-GPU configurations.
                input = (
                    _select_final_token_activations(
                        inputs[0], batch_size, sequence_length
                    )
                    .detach()
                    .clone()
                    .cpu()
                )
                output = (
                    _select_final_token_activations(
                        outputs, batch_size, sequence_length
                    )
                    .detach()
                    .clone()
                    .cpu()
                )

                # The modules associated with a component (e.g. expert MLPs)
                # are not necessarily invoked in order, nor are all of them
                # necessarily invoked in each inference step, so we cannot
                # use a list here.
                module_io[layer_index][component][module_index] = (input, output)

            return hook

        hook_handles: list[RemovableHandle] = []

        for layer_index in range(len(self.get_layers())):
            for component, modules in self.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    hook_handles.append(
                        module.register_forward_hook(
                            get_hook(layer_index, component, module_index)
                        )
                    )

        try:
            self._generate_inputs(
                prompt_inputs,
                max_new_tokens=1,
                use_cache=False,
            )
        finally:
            for hook_handle in hook_handles:
                hook_handle.remove()

        return module_io

    def get_module_io_batched(
        self,
        prompts: list[Prompt],
    ) -> ModuleIO:
        # Aggregating batch results is more complicated for module I/O
        # than for other get_*_batched methods, because the structure of the results
        # might differ between batches, as whether individual modules activate
        # can depend on the prompt (in particular for MoE models).
        # In practice, inhomogeneous results should be very rare, but to be fully
        # generic, this logic is required.
        module_io_batches: list[ModuleIO] = self._run_batched(
            "module_io",
            prompts,
            self.get_module_io,
        )

        module_io: ModuleIO = []

        for layer_index in range(len(self.get_layers())):
            module_io.append({})

            for module_io_batch in module_io_batches:
                for component, io_map in module_io_batch[layer_index].items():
                    if component not in module_io[layer_index]:
                        module_io[layer_index][component] = {}

                    for module_index in io_map:
                        if module_index not in module_io[layer_index][component]:
                            # This is a placeholder; the actual aggregation happens below.
                            # We need to iterate over the batches twice because we don't
                            # know in advance which components and module indices are present.
                            module_io[layer_index][component][module_index] = (
                                torch.empty(0),
                                torch.empty(0),
                            )

            for component, io_map in module_io[layer_index].items():
                for module_index in io_map:
                    inputs_outputs = [
                        module_io_batch[layer_index][component][module_index]
                        for module_io_batch in module_io_batches
                        if component in module_io_batch[layer_index]
                        and module_index in module_io_batch[layer_index][component]
                    ]
                    input = torch.cat(
                        [input_output[0] for input_output in inputs_outputs],
                        dim=0,
                    )
                    output = torch.cat(
                        [input_output[1] for input_output in inputs_outputs],
                        dim=0,
                    )

                    # The key already exists, and replacing existing values
                    # in a dictionary while iterating over the same dictionary
                    # is safe in Python.
                    module_io[layer_index][component][module_index] = (input, output)

        return module_io

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        # We only generate one token, and we return the raw logits over the vocabulary
        # at that token position, for each prompt.
        _, outputs = self.generate(
            prompts,
            max_new_tokens=1,
            output_logits=True,
            return_dict_in_generate=True,
            use_cache=False,
        )

        # This cast is valid because GenerateDecoderOnlyOutput is the return type
        # of model.generate with return_dict_in_generate=True.
        outputs = cast(GenerateDecoderOnlyOutput, outputs)

        # Logits for the first (only) generated token.
        # Use raw logits, not processed generation scores; processors can insert
        # -inf for suppressed tokens, which can make KL divergence evaluate to NaN.
        # This cast is valid because we passed output_logits=True above.
        logits = cast(tuple[FloatTensor], outputs.logits)[0]

        # The returned tensor has shape (prompt, token).
        if self.settings.offload_outputs_to_cpu:
            del outputs
            logits = logits.cpu()
            empty_cache()

        return logits

    def get_logits_batched(self, prompts: list[Prompt]) -> Tensor:
        logits = self._run_batched("logits", prompts, self.get_logits)

        return torch.cat(logits, dim=0)

    def _render_chat(
        self,
        chat: list[dict[str, str]],
        **template_kwargs: Any,
    ) -> str:
        # This cast is valid because str is the return type
        # for single-chat operation with tokenize=False.
        return cast(
            str,
            self.tokenizer.apply_chat_template(
                self._apply_system_role(chat),
                add_generation_prompt=True,
                tokenize=False,
                **template_kwargs,
            ),
        )

    def response_prefix_skips_thinking(self) -> bool:
        """
        Whether the response prefix closes a Chain-of-Thought block, which means
        that the trials were evaluated with the model's thinking skipped.
        """
        response_prefix = self.settings.response_prefix or ""
        return any(
            cot_finalizer in response_prefix
            for _, cot_finalizer in self.settings.chain_of_thought_blocks
        )

    def chat_template_switches_thinking(self) -> bool:
        """
        Whether the chat template supports the enable_thinking variable
        that many thinking models (e.g. Qwen3) use to turn thinking on and off.
        """
        chat = [{"role": "user", "content": "Hi"}]
        try:
            return self._render_chat(chat, enable_thinking=True) != self._render_chat(
                chat, enable_thinking=False
            )
        except Exception:
            return False

    def can_switch_thinking(self) -> bool:
        return (
            self.response_prefix_skips_thinking()
            or self.chat_template_switches_thinking()
        )

    def get_chat_prompt(
        self,
        chat: list[dict[str, str]],
        thinking: bool | None = None,
    ) -> str:
        """
        Renders the chat for generating the next assistant message.

        If thinking is None, the chat template decides whether the model thinks.
        If thinking is True, the template's enable_thinking variable is set to True
        (templates that don't use it ignore it), and the response prefix is not
        used. If thinking is False and the response prefix skips thinking, the prompt
        ends like the prompts that the trials were evaluated with, and otherwise the
        template's enable_thinking variable is set to False.
        """
        if thinking is None:
            return self._render_chat(chat)

        if thinking:
            return self._render_chat(chat, enable_thinking=True)

        if self.response_prefix_skips_thinking():
            # Setting enable_thinking=False as well would make templates that
            # support it (e.g. Qwen3) insert a second closed block before the prefix.
            return self._render_chat(chat) + cast(str, self.settings.response_prefix)

        return self._render_chat(chat, enable_thinking=False)

    def stream_chat_response(
        self,
        chat: list[dict[str, str]],
        thinking: bool | None = None,
    ) -> str:
        chat_prompt = self.get_chat_prompt(chat, thinking)

        inputs = self.tokenizer(
            chat_prompt,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to(self.model.device)

        streamer = TextStreamer(
            # The TextStreamer constructor annotates this parameter with the AutoTokenizer
            # type, which makes no sense because AutoTokenizer is a factory class,
            # not a base class that tokenizers inherit from.
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        # FIXME: The type checker has been disabled here because of the extremely complex
        #        interplay between different generate() signatures and dynamic delegation.
        outputs = self.model.generate(
            **inputs,
            streamer=streamer,
            max_new_tokens=4096,
        )  # ty:ignore[call-non-callable]

        # This cast is valid because str is the return type
        # when passing a sequence of token IDs.
        return cast(
            str,
            self.tokenizer.decode(
                outputs[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ),
        )
