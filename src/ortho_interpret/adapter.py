"""Universal Architecture Adapter for HuggingFace CausalLM and multimodal text backbones.

Automatically discovers residual-stream decoder layers, hidden dimension, input
token embeddings, residual-writing attention/MLP projections, and chat template
formatting across Qwen2/2.5/3, Llama, Mistral, Gemma 2/3/4, Phi, GPT-2, and GPT-NeoX.
"""

from __future__ import annotations

import gc
import inspect
import platform
from dataclasses import asdict, dataclass
from typing import Any

import psutil
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

_LAYER_CONTAINER_CANDIDATES: tuple[str, ...] = (
    "model.language_model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.layers",
    "transformer.h",
    "gpt_neox.layers",
    "model.decoder.layers",
    "transformer.blocks",
    "layers",
)

_EMBED_PATH_CANDIDATES: tuple[str, ...] = (
    "model.language_model.embed_tokens",
    "language_model.model.embed_tokens",
    "language_model.embed_tokens",
    "model.embed_tokens",
    "transformer.wte",
    "gpt_neox.embed_in",
    "model.decoder.embed_tokens",
    "embed_tokens",
)

_ATTN_OUT_CANDIDATES: tuple[str, ...] = (
    "self_attn.o_proj",
    "self_attn.out_proj",
    "self_attention.dense",
    "attention.dense",
    "attention.o_proj",
    "attn.c_proj",
    "attn.out_proj",
)

_MLP_DOWN_CANDIDATES: tuple[str, ...] = (
    "mlp.down_proj",
    "mlp.c_proj",
    "mlp.dense_4h_to_h",
    "mlp.fc2",
    "mlp.w2",
    "feed_forward.down_proj",
    "feed_forward.w2",
)

_MOE_CONTAINER_CANDIDATES: tuple[str, ...] = (
    "mlp.experts",
    "block_sparse_moe.experts",
    "feed_forward.experts",
)

_MOE_EXPERT_DOWN_CANDIDATES: tuple[str, ...] = ("down_proj", "w2", "c_proj", "fc2")


@dataclass(frozen=True)
class ModelSpec:
    """Resolved architectural specification for a loaded language model."""

    model_id: str
    architecture_type: str
    model_class: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int | None
    vocab_size: int
    tie_word_embeddings: bool
    dtype: str
    layer_container_path: str
    embed_tokens_path: str
    attn_out_paths: list[str]
    mlp_down_paths: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize specification to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ProjectionTarget:
    """Descriptor for a weight module that writes directly to the residual stream."""

    name: str
    module: nn.Module
    layout: str  # "out_in" for nn.Linear [H, in], "in_out" for Conv1D/Embedding [in, H]


def resolve_dtype(dtype_arg: str = "auto", device: str = "auto") -> torch.dtype:
    """Select an appropriate torch.dtype for CPU or CUDA execution."""
    normalized = dtype_arg.lower().strip()
    if normalized in {"float32", "fp32"}:
        return torch.float32
    if normalized in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if normalized in {"float16", "fp16"}:
        return torch.float16
    if normalized != "auto":
        raise ValueError(f"Unsupported dtype '{dtype_arg}'. Choose auto, float32, bfloat16, or float16.")

    use_cuda = (device == "cuda") or (device == "auto" and torch.cuda.is_available())
    if use_cuda:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def get_hardware_specs(dtype: torch.dtype) -> dict[str, Any]:
    """Collect CPU, RAM, GPU, and runtime metadata."""
    vm = psutil.virtual_memory()
    specs: dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cpu_processor": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "cuda_available": torch.cuda.is_available(),
        "dtype": str(dtype),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        specs["gpu_name"] = props.name
        specs["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    return specs


def release_cuda_memory() -> None:
    """Collect unreachable Python objects and release unused PyTorch CUDA cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def clear_model_hooks(model: nn.Module) -> None:
    """Detach Accelerate device/offload hooks from `model` to break reference cycles."""
    try:
        from accelerate.hooks import remove_hook_from_submodules
    except ImportError:
        return
    remove_hook_from_submodules(model)


def is_cuda_oom(exc: BaseException) -> bool:
    """Return True if `exc` represents a CUDA out-of-memory failure."""
    oom_cls = getattr(torch, "OutOfMemoryError", None)
    cuda_oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if cuda_oom_cls is not None and isinstance(exc, cuda_oom_cls):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "cublas_status_alloc_failed" in msg
    return False


def supports_forward_kwarg(model: nn.Module, kwarg_name: str) -> bool:
    """Return True when `model.forward` explicitly declares `kwarg_name`."""
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    return kwarg_name in sig.parameters


def _build_auto_max_memory(use_cuda: bool) -> dict[int | str, str]:
    """Build GPU/CPU memory budgets leaving activation headroom under device_map='auto'."""
    total_ram_gb = psutil.virtual_memory().total / (1024**3)
    cpu_cap_gb = max(8, int(total_ram_gb * 0.75))
    max_memory: dict[int | str, str] = {"cpu": f"{cpu_cap_gb}GiB"}
    if not use_cuda or not torch.cuda.is_available():
        return max_memory

    for idx in range(torch.cuda.device_count()):
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        except Exception:  # noqa: BLE001
            total_bytes = torch.cuda.get_device_properties(idx).total_memory
            free_bytes = total_bytes
        usable_bytes = min(free_bytes, total_bytes)
        reserve_bytes = min(
            int(3.0 * (1024**3)),
            max(int(total_bytes * 0.12), min(int(1.5 * (1024**3)), int(total_bytes * 0.25))),
        )
        budget_mib = max(512, int((usable_bytes - reserve_bytes) / (1024**2)))
        max_memory[idx] = f"{budget_mib}MiB"
    return max_memory


def _resolve_attr_path(root: Any, dotted_path: str) -> Any | None:
    """Traverse a dotted attribute path safely, returning None if missing."""
    curr = root
    for part in dotted_path.split("."):
        if not hasattr(curr, part):
            return None
        curr = getattr(curr, part)
    return curr


def _get_text_config(config: Any) -> Any:
    """Return the text/language sub-config for multimodal configs, or config itself."""
    if hasattr(config, "get_text_config"):
        try:
            text_cfg = config.get_text_config()
            if text_cfg is not None:
                return text_cfg
        except Exception:  # noqa: BLE001
            pass
    if hasattr(config, "text_config") and config.text_config is not None:
        return config.text_config
    return config


def _read_config_int(cfg: Any, attr_names: tuple[str, ...]) -> int | None:
    """Read the first available integer attribute from a config object."""
    for name in attr_names:
        val = getattr(cfg, name, None)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _is_non_language_path(path: str) -> bool:
    """Filter out vision/audio encoders when scanning multimodal architectures."""
    lowered = path.lower()
    return any(tok in lowered for tok in ("vision", "visual", "audio", "mm_projector"))


def _infer_weight_layout(module: nn.Module, hidden_size: int) -> str:
    """Determine whether module.weight is [hidden_size, in] ('out_in') or [in, hidden_size] ('in_out')."""
    if isinstance(module, nn.Embedding) or type(module).__name__ == "Conv1D":
        return "in_out"
    if isinstance(module, nn.Linear):
        return "out_in"
    weight = getattr(module, "weight", None)
    if weight is not None and weight.ndim == 2:
        if weight.shape[0] == hidden_size and weight.shape[1] != hidden_size:
            return "out_in"
        if weight.shape[1] == hidden_size and weight.shape[0] != hidden_size:
            return "in_out"
    return "out_in"


class ArchitectureAdapter:
    """Uniform wrapper over diverse HuggingFace CausalLM and multimodal text backbones."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any | None,
        spec: ModelSpec,
        layers: nn.ModuleList,
        embed_tokens: nn.Module,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.spec = spec
        self.layers = layers
        self.embed_tokens = embed_tokens

    @classmethod
    def inspect_config(cls, model_id: str, trust_remote_code: bool = False) -> dict[str, Any]:
        """Inspect remote/local model config metadata without downloading weights."""
        raw_cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        text_cfg = _get_text_config(raw_cfg)
        return {
            "model_id": model_id,
            "model_type": getattr(raw_cfg, "model_type", "unknown"),
            "text_model_type": getattr(text_cfg, "model_type", "unknown"),
            "architectures": getattr(raw_cfg, "architectures", []),
            "hidden_size": _read_config_int(text_cfg, ("hidden_size", "n_embd", "d_model")),
            "num_hidden_layers": _read_config_int(
                text_cfg, ("num_hidden_layers", "n_layer", "num_layers")
            ),
            "num_attention_heads": _read_config_int(
                text_cfg, ("num_attention_heads", "n_head")
            ),
            "vocab_size": _read_config_int(text_cfg, ("vocab_size",)),
            "has_nested_text_config": text_cfg is not raw_cfg,
        }

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        model_id: str = "",
        tokenizer: Any | None = None,
    ) -> ArchitectureAdapter:
        """Auto-detect architecture paths and construct an ArchitectureAdapter."""
        raw_cfg = getattr(model, "config", None)
        if raw_cfg is None:
            raise ValueError("Model must expose a .config attribute.")

        text_cfg = _get_text_config(raw_cfg)
        hidden_size = _read_config_int(text_cfg, ("hidden_size", "n_embd", "d_model"))
        num_layers = _read_config_int(
            text_cfg, ("num_hidden_layers", "n_layer", "num_layers")
        )
        num_heads = _read_config_int(text_cfg, ("num_attention_heads", "n_head"))
        vocab_size = _read_config_int(text_cfg, ("vocab_size",)) or 0

        if hidden_size is None or num_layers is None:
            raise ValueError(
                f"Could not resolve hidden_size ({hidden_size}) or num_hidden_layers ({num_layers}) "
                f"from config {type(raw_cfg).__name__}."
            )

        layer_path, layers = cls._resolve_layers(model, num_layers)
        embed_path, embed_tokens = cls._resolve_embeddings(model, hidden_size)
        attn_paths, mlp_paths = cls._discover_layer_projection_paths(layers[0], hidden_size)

        tie_emb = bool(
            getattr(raw_cfg, "tie_word_embeddings", False)
            or getattr(text_cfg, "tie_word_embeddings", False)
        )
        try:
            dtype_str = str(next(model.parameters()).dtype)
        except StopIteration:
            dtype_str = "unknown"

        spec = ModelSpec(
            model_id=model_id or getattr(raw_cfg, "_name_or_path", "unknown"),
            architecture_type=str(getattr(text_cfg, "model_type", getattr(raw_cfg, "model_type", "unknown"))),
            model_class=type(model).__name__,
            hidden_size=hidden_size,
            num_hidden_layers=len(layers),
            num_attention_heads=num_heads,
            vocab_size=vocab_size,
            tie_word_embeddings=tie_emb,
            dtype=dtype_str,
            layer_container_path=layer_path,
            embed_tokens_path=embed_path,
            attn_out_paths=attn_paths,
            mlp_down_paths=mlp_paths,
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            spec=spec,
            layers=layers,
            embed_tokens=embed_tokens,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        device: str = "auto",
        dtype: str = "auto",
        trust_remote_code: bool = False,
    ) -> ArchitectureAdapter:
        """Load a HuggingFace model and tokenizer and wrap them in an adapter."""
        torch_dtype = resolve_dtype(dtype_arg=dtype, device=device)

        tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is not None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            elif tokenizer.unk_token_id is not None:
                tokenizer.pad_token_id = tokenizer.unk_token_id

        load_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": trust_remote_code,
        }

        use_cuda = (device == "cuda") or (device == "auto" and torch.cuda.is_available())
        if device == "auto":
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = _build_auto_max_memory(use_cuda)

        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        if device in ("cpu", "cuda"):
            model = model.to(device)
        model.eval()

        if hasattr(model, "generation_config"):
            model.generation_config.do_sample = False
            model.generation_config.temperature = None
            model.generation_config.top_p = None
            model.generation_config.top_k = None

        return cls.from_model(model=model, model_id=model_id, tokenizer=tokenizer)

    @staticmethod
    def _resolve_layers(model: nn.Module, expected_num_layers: int) -> tuple[str, nn.ModuleList]:
        """Locate the primary language decoder ModuleList."""
        for candidate in _LAYER_CONTAINER_CANDIDATES:
            mod = _resolve_attr_path(model, candidate)
            if isinstance(mod, nn.ModuleList) and len(mod) > 0:
                if len(mod) == expected_num_layers:
                    return candidate, mod

        for candidate in _LAYER_CONTAINER_CANDIDATES:
            mod = _resolve_attr_path(model, candidate)
            if isinstance(mod, nn.ModuleList) and len(mod) > 0:
                return candidate, mod

        for name, mod in model.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) == expected_num_layers:
                if not _is_non_language_path(name):
                    return name, mod

        raise AttributeError(
            f"Unable to locate decoder ModuleList of length {expected_num_layers} "
            f"in {type(model).__name__}."
        )

    @staticmethod
    def _resolve_embeddings(model: nn.Module, hidden_size: int) -> tuple[str, nn.Module]:
        """Locate the token embedding layer writing to the initial residual stream."""
        if hasattr(model, "get_input_embeddings"):
            emb = model.get_input_embeddings()
            if emb is not None and hasattr(emb, "weight") and emb.weight.shape[-1] == hidden_size:
                for name, mod in model.named_modules():
                    if mod is emb:
                        return name, emb
                return "input_embeddings", emb

        for candidate in _EMBED_PATH_CANDIDATES:
            mod = _resolve_attr_path(model, candidate)
            if mod is not None and hasattr(mod, "weight") and mod.weight.shape[-1] == hidden_size:
                return candidate, mod

        raise AttributeError(f"Unable to locate input token embedding module in {type(model).__name__}.")

    @staticmethod
    def _discover_layer_projection_paths(
        sample_layer: nn.Module, hidden_size: int
    ) -> tuple[list[str], list[str]]:
        """Discover attention output and MLP down projection paths inside a decoder layer."""
        attn_paths: list[str] = []
        for cand in _ATTN_OUT_CANDIDATES:
            mod = _resolve_attr_path(sample_layer, cand)
            if mod is not None and hasattr(mod, "weight"):
                attn_paths.append(cand)
                break

        mlp_paths: list[str] = []
        for cand in _MLP_DOWN_CANDIDATES:
            mod = _resolve_attr_path(sample_layer, cand)
            if mod is not None and hasattr(mod, "weight"):
                mlp_paths.append(cand)
                break

        if not mlp_paths:
            for moe_path in _MOE_CONTAINER_CANDIDATES:
                experts = _resolve_attr_path(sample_layer, moe_path)
                if isinstance(experts, nn.ModuleList) and len(experts) > 0:
                    for idx in range(len(experts)):
                        for sub in _MOE_EXPERT_DOWN_CANDIDATES:
                            cand = f"{moe_path}.{idx}.{sub}"
                            mod = _resolve_attr_path(sample_layer, cand)
                            if mod is not None and hasattr(mod, "weight"):
                                mlp_paths.append(cand)
                                break
                    if mlp_paths:
                        break

        if not attn_paths and not mlp_paths:
            # Generic fallback: scan leaf submodules whose output dimension matches hidden_size
            for name, mod in sample_layer.named_modules():
                if not hasattr(mod, "weight") or mod.weight.ndim != 2:
                    continue
                layout = _infer_weight_layout(mod, hidden_size)
                out_dim = mod.weight.shape[0] if layout == "out_in" else mod.weight.shape[1]
                if out_dim != hidden_size:
                    continue
                lower = name.lower()
                if any(k in lower for k in ("o_proj", "out_proj", "dense", "c_proj")) and "mlp" not in lower:
                    attn_paths.append(name)
                elif any(k in lower for k in ("down_proj", "c_proj", "dense_4h_to_h", "fc2", "w2")):
                    mlp_paths.append(name)

        return attn_paths, mlp_paths

    def iter_residual_projections(self, layer_idx: int) -> list[ProjectionTarget]:
        """Return all residual-writing ProjectionTarget modules in decoder layer `layer_idx`."""
        layer = self.layers[layer_idx]
        targets: list[ProjectionTarget] = []
        for rel_path in [*self.spec.attn_out_paths, *self.spec.mlp_down_paths]:
            mod = _resolve_attr_path(layer, rel_path)
            if mod is not None and hasattr(mod, "weight"):
                targets.append(
                    ProjectionTarget(
                        name=f"layer_{layer_idx}.{rel_path}",
                        module=mod,
                        layout=_infer_weight_layout(mod, self.spec.hidden_size),
                    )
                )
        return targets

    def get_embedding_target(self) -> ProjectionTarget:
        """Return the ProjectionTarget for the token embedding matrix."""
        return ProjectionTarget(
            name=self.spec.embed_tokens_path,
            module=self.embed_tokens,
            layout="in_out",
        )

    def get_input_device(self) -> torch.device:
        """Resolve the execution device for input tensors (handles offloaded modules)."""
        emb_weight = getattr(self.embed_tokens, "weight", None)
        if emb_weight is not None and emb_weight.device.type != "meta":
            return emb_weight.device

        hook = getattr(self.embed_tokens, "_hf_hook", None)
        exec_dev = getattr(hook, "execution_device", None)
        if exec_dev is not None:
            return torch.device(exec_dev)

        for param in self.model.parameters():
            if param.device.type != "meta":
                return param.device
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def format_chat(
        tokenizer: Any,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> str:
        """Format chat turns cleanly across text and multimodal Jinja templates."""
        has_template = bool(getattr(tokenizer, "chat_template", None))
        if has_template and hasattr(tokenizer, "apply_chat_template"):
            try:
                return str(
                    tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=add_generation_prompt
                    )
                )
            except Exception:  # noqa: BLE001
                # Some multimodal templates (e.g. Gemma3/4) expect structured content lists.
                structured = [
                    {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
                    for m in messages
                ]
                try:
                    return str(
                        tokenizer.apply_chat_template(
                            structured, tokenize=False, add_generation_prompt=add_generation_prompt
                        )
                    )
                except Exception:  # noqa: BLE001
                    pass

        parts = []
        for msg in messages:
            role = msg["role"].capitalize()
            parts.append(f"{role}: {msg['content']}")
        if add_generation_prompt:
            parts.append("Assistant:")
        return "\n".join(parts)
