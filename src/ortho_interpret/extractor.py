"""Hook-based residual stream activation extraction and Difference-in-Means solver."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F
from tqdm import tqdm

from ortho_interpret.adapter import (
    ArchitectureAdapter,
    is_cuda_oom,
    release_cuda_memory,
    supports_forward_kwarg,
)


def get_last_non_padding_indices(attention_mask: torch.Tensor) -> torch.Tensor:
    """Return the index of the final non-padding token for each sequence in a batch."""
    seq_len = attention_mask.shape[1]
    positions = torch.arange(1, seq_len + 1, device=attention_mask.device).unsqueeze(0)
    return (attention_mask.long() * positions).argmax(dim=1)


def extract_residual_activations(
    adapter: ArchitectureAdapter,
    formatted_prompts: list[str],
    batch_size: int = 8,
    label: str = "split",
    show_progress: bool = True,
) -> torch.Tensor:
    """Extract final-prompt-token residual activations [N, num_layers, hidden_size]."""
    if adapter.tokenizer is None:
        raise ValueError("ArchitectureAdapter requires a tokenizer to extract activations.")

    num_layers = adapter.spec.num_hidden_layers
    hidden_size = adapter.spec.hidden_size
    input_device = adapter.get_input_device()
    num_prompts = len(formatted_prompts)

    activations = torch.empty((num_prompts, num_layers, hidden_size), dtype=torch.float32)
    batch_state: dict[str, Any] = {"last_idx": None, "buffer": None}

    def make_hook(layer_idx: int):
        def hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            last_idx = batch_state["last_idx"]
            batch_rows = torch.arange(hidden.shape[0], device=hidden.device)
            token_acts = hidden[batch_rows, last_idx.to(hidden.device), :]
            batch_state["buffer"][:, layer_idx, :] = token_acts.detach().to(
                device="cpu", dtype=torch.float32
            )

        return hook

    handles = [
        layer.register_forward_hook(make_hook(layer_idx))
        for layer_idx, layer in enumerate(adapter.layers)
    ]

    extra_fwd_kwargs: dict[str, Any] = (
        {"logits_to_keep": 1} if supports_forward_kwarg(adapter.model, "logits_to_keep") else {}
    )

    cur_batch = max(1, batch_size)
    start = 0
    pbar = (
        tqdm(total=num_prompts, desc=f"Extracting [{label}]", leave=False)
        if show_progress
        else None
    )
    try:
        with torch.no_grad():
            while start < num_prompts:
                end = min(start + cur_batch, num_prompts)
                batch_prompts = formatted_prompts[start:end]
                input_ids = None
                attention_mask = None
                outputs = None
                try:
                    encoded = adapter.tokenizer(
                        batch_prompts,
                        return_tensors="pt",
                        padding=True,
                        add_special_tokens=False,
                    )
                    input_ids = encoded["input_ids"].to(input_device)
                    attention_mask = encoded["attention_mask"].to(input_device)

                    batch_state["last_idx"] = get_last_non_padding_indices(attention_mask)
                    batch_state["buffer"] = torch.empty(
                        (end - start, num_layers, hidden_size), dtype=torch.float32
                    )

                    outputs = adapter.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                        **extra_fwd_kwargs,
                    )
                    activations[start:end] = batch_state["buffer"]
                except Exception as exc:  # noqa: BLE001
                    if not is_cuda_oom(exc) or cur_batch <= 1:
                        raise
                    del input_ids, attention_mask, outputs
                    batch_state["buffer"] = None
                    batch_state["last_idx"] = None
                    release_cuda_memory()
                    cur_batch = max(1, cur_batch // 2)
                    print(
                        f"[ortho-cli] CUDA OOM during extraction [{label}]; "
                        f"retrying with batch_size={cur_batch}"
                    )
                    continue

                del input_ids, attention_mask, outputs
                batch_state["buffer"] = None
                batch_state["last_idx"] = None
                if pbar is not None:
                    pbar.update(end - start)
                start = end
    finally:
        if pbar is not None:
            pbar.close()
        for handle in handles:
            handle.remove()

    return activations


def compute_refusal_directions(
    harmful_acts: torch.Tensor, harmless_acts: torch.Tensor
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]], dict[str, Any]]:
    """Compute per-layer mean vectors, difference-in-means, L2 norms, and cosine stability."""
    t_start = time.perf_counter()
    harmful_mean = harmful_acts.mean(dim=0)
    harmless_mean = harmless_acts.mean(dim=0)
    raw_diff = harmful_mean - harmless_mean

    diff_norms = torch.linalg.norm(raw_diff, ord=2, dim=1)
    unit_dirs = raw_diff / diff_norms.clamp(min=1e-12).unsqueeze(1)

    harmful_mean_norms = torch.linalg.norm(harmful_mean, ord=2, dim=1)
    harmless_mean_norms = torch.linalg.norm(harmless_mean, ord=2, dim=1)

    num_layers = unit_dirs.shape[0]
    consec_cos: list[float | None] = []
    for layer_idx in range(num_layers):
        if layer_idx < num_layers - 1:
            sim = float(
                F.cosine_similarity(
                    unit_dirs[layer_idx].unsqueeze(0),
                    unit_dirs[layer_idx + 1].unsqueeze(0),
                ).item()
            )
            consec_cos.append(sim)
        else:
            consec_cos.append(None)

    layer_stats: list[dict[str, Any]] = []
    for layer_idx in range(num_layers):
        cos_val = consec_cos[layer_idx]
        layer_stats.append(
            {
                "layer_idx": layer_idx,
                "diff_l2_norm": round(float(diff_norms[layer_idx].item()), 4),
                "consecutive_cosine_sim": round(cos_val, 6) if cos_val is not None else None,
                "harmful_mean_norm": round(float(harmful_mean_norms[layer_idx].item()), 4),
                "harmless_mean_norm": round(float(harmless_mean_norms[layer_idx].item()), 4),
            }
        )

    valid_cos = [c for c in consec_cos if c is not None]
    peak_norm_layer = int(torch.argmax(diff_norms).item())
    min_cos_layer = int(min(range(len(valid_cos)), key=lambda i: valid_cos[i])) if valid_cos else 0
    max_cos_layer = int(max(range(len(valid_cos)), key=lambda i: valid_cos[i])) if valid_cos else 0

    summary: dict[str, Any] = {
        "num_layers": num_layers,
        "hidden_size": int(unit_dirs.shape[1]),
        "peak_diff_l2_norm_layer": peak_norm_layer,
        "peak_diff_l2_norm": round(float(diff_norms[peak_norm_layer].item()), 4),
        "final_layer_diff_l2_norm": round(float(diff_norms[-1].item()), 4),
        "mean_consecutive_cosine_sim": (
            round(sum(valid_cos) / len(valid_cos), 6) if valid_cos else None
        ),
        "min_consecutive_cosine_sim": (
            {
                "layer_pair": f"{min_cos_layer}->{min_cos_layer + 1}",
                "value": round(valid_cos[min_cos_layer], 6),
            }
            if valid_cos
            else None
        ),
        "max_consecutive_cosine_sim": (
            {
                "layer_pair": f"{max_cos_layer}->{max_cos_layer + 1}",
                "value": round(valid_cos[max_cos_layer], 6),
            }
            if valid_cos
            else None
        ),
        "solve_seconds": round(time.perf_counter() - t_start, 3),
    }

    tensors = {
        "unit_refusal_directions": unit_dirs,
        "raw_diff_vectors": raw_diff,
        "harmful_mean": harmful_mean,
        "harmless_mean": harmless_mean,
        "diff_l2_norms": diff_norms,
        "harmful_acts": harmful_acts,
        "harmless_acts": harmless_acts,
    }
    return tensors, layer_stats, summary
