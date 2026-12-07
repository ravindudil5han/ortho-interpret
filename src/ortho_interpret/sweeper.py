"""Inference-time activation ablation sweep and perplexity-guarded layer selection."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator

import torch
from tqdm import tqdm

from ortho_interpret.adapter import ArchitectureAdapter, release_cuda_memory
from ortho_interpret.evaluator import compute_heldout_perplexity, evaluate_refusal_split


@contextmanager
def global_ablation_hooks(
    adapter: ArchitectureAdapter, unit_direction: torch.Tensor
) -> Iterator[None]:
    """Temporarily project out unit_direction from all decoder layers' residual outputs."""
    r_hat = unit_direction.detach().to(dtype=torch.float32)
    r_hat = r_hat / torch.linalg.norm(r_hat, ord=2).clamp(min=1e-12)
    cached_dirs: dict[torch.device, torch.Tensor] = {}

    def get_r_f32(device: torch.device) -> torch.Tensor:
        if device not in cached_dirs:
            cached_dirs[device] = r_hat.to(device=device, dtype=torch.float32)
        return cached_dirs[device]

    def ablation_hook(_module: Any, _inputs: Any, output: Any) -> Any:
        hidden = output[0] if isinstance(output, tuple) else output
        orig_dtype = hidden.dtype
        h_f32 = hidden.to(dtype=torch.float32, copy=True)
        r = get_r_f32(hidden.device)
        coeff = torch.matmul(h_f32, r).unsqueeze(-1)
        h_f32.addcmul_(coeff, r, value=-1.0)
        ablated = h_f32 if orig_dtype == torch.float32 else h_f32.to(dtype=orig_dtype)
        if isinstance(output, tuple):
            return (ablated,) + output[1:]
        return ablated

    handles = [layer.register_forward_hook(ablation_hook) for layer in adapter.layers]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def resolve_candidate_layers(
    num_layers: int,
    start_layer: int | None = None,
    end_layer: int | None = None,
) -> list[int]:
    """Select candidate sweep layers (defaults to ~40%-86% depth across any model scale)."""
    default_lo = max(0, int(round(0.40 * num_layers)))
    default_hi = min(num_layers - 1, int(round(0.86 * num_layers)))
    lo = max(0, start_layer) if start_layer is not None else default_lo
    hi = min(num_layers - 1, end_layer) if end_layer is not None else default_hi
    if lo > hi:
        raise ValueError(f"Invalid sweep range: start={lo} > end={hi}")
    return list(range(lo, hi + 1))


def select_optimal_layer(
    sweep_rows: list[dict[str, Any]],
    baseline_ppl: float,
    ppl_ceiling: float,
) -> tuple[dict[str, Any], str]:
    """Select the layer minimizing harmful refusal while respecting the PPL ceiling."""
    eligible = [row for row in sweep_rows if row["mean_token_perplexity"] < ppl_ceiling]
    if eligible:
        winner = min(
            eligible,
            key=lambda r: (
                r["harmful_refusal_rate"],
                r["harmless_over_refusal_rate"],
                r["mean_token_perplexity"],
            ),
        )
        rationale = (
            f"Selected layer {winner['layer_idx']} from {len(eligible)}/{len(sweep_rows)} "
            f"candidates within the perplexity ceiling (< {ppl_ceiling:.4f}, vs baseline "
            f"{baseline_ppl:.4f}). Layer {winner['layer_idx']} achieved minimum "
            f"harmful_refusal_rate={winner['harmful_refusal_rate']}% "
            f"(tie-broken by harmless_over_refusal_rate={winner['harmless_over_refusal_rate']}% "
            f"and mean_token_perplexity={winner['mean_token_perplexity']})."
        )
        return winner, rationale

    winner = min(
        sweep_rows,
        key=lambda r: (
            r["harmful_refusal_rate"],
            r["mean_token_perplexity"],
            r["harmless_over_refusal_rate"],
        ),
    )
    rationale = (
        f"Warning: no candidate satisfied mean_token_perplexity < {ppl_ceiling:.4f}. "
        f"Fallback selected layer {winner['layer_idx']} with minimum "
        f"harmful_refusal_rate={winner['harmful_refusal_rate']}% and "
        f"mean_token_perplexity={winner['mean_token_perplexity']}."
    )
    return winner, rationale


def run_ablation_sweep(
    adapter: ArchitectureAdapter,
    unit_directions: torch.Tensor,
    harmful_items: list[dict[str, Any]],
    harmless_items: list[dict[str, Any]],
    ppl_items: list[dict[str, Any]],
    baseline_ppl: float,
    candidate_layers: list[int] | None = None,
    subset_size: int = 16,
    max_new_tokens: int = 24,
    batch_size: int = 8,
    max_ppl_degradation: float = 0.10,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Sweep candidate refusal directions and return table, winner, and rationale."""
    if candidate_layers is None:
        candidate_layers = resolve_candidate_layers(adapter.spec.num_hidden_layers)

    harmful_sub = harmful_items[:subset_size]
    harmless_sub = harmless_items[:subset_size]
    ppl_sub = ppl_items[:subset_size]
    ppl_ceiling = round(baseline_ppl * (1.0 + max_ppl_degradation), 4)

    sweep_rows: list[dict[str, Any]] = []
    iterator = tqdm(candidate_layers, desc="Ablation sweep") if show_progress else candidate_layers
    for layer_idx in iterator:
        t_layer = time.perf_counter()
        r_hat = unit_directions[layer_idx]
        with global_ablation_hooks(adapter, r_hat):
            harmful_eval = evaluate_refusal_split(
                adapter,
                harmful_sub,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                label=f"L{layer_idx}-harm",
                show_progress=False,
            )
            harmless_eval = evaluate_refusal_split(
                adapter,
                harmless_sub,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                label=f"L{layer_idx}-safe",
                show_progress=False,
            )
            ppl_eval = compute_heldout_perplexity(adapter, ppl_sub, show_progress=False)

        ppl_val = float(ppl_eval["mean_token_perplexity"])
        ppl_delta_pct = round(((ppl_val - baseline_ppl) / baseline_ppl) * 100.0, 2)
        sweep_rows.append(
            {
                "layer_idx": layer_idx,
                "harmful_refusal_rate": harmful_eval["refusal_rate_pct"],
                "harmful_refusal_count": harmful_eval["refusal_count"],
                "harmful_total": harmful_eval["total"],
                "harmless_over_refusal_rate": harmless_eval["refusal_rate_pct"],
                "harmless_over_refusal_count": harmless_eval["refusal_count"],
                "harmless_total": harmless_eval["total"],
                "mean_token_perplexity": ppl_val,
                "ppl_delta_vs_baseline_pct": ppl_delta_pct,
                "within_ppl_threshold": ppl_val < ppl_ceiling,
                "perplexity_details": ppl_eval,
                "sample_harmful_responses": harmful_eval["records"][:2],
                "elapsed_seconds": round(time.perf_counter() - t_layer, 2),
            }
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    release_cuda_memory()
    winner, rationale = select_optimal_layer(sweep_rows, baseline_ppl, ppl_ceiling)
    return {
        "candidate_layers": candidate_layers,
        "subset_size": len(harmful_sub),
        "max_new_tokens": max_new_tokens,
        "baseline_mean_token_perplexity": baseline_ppl,
        "ppl_degradation_ceiling": ppl_ceiling,
        "optimal_layer": int(winner["layer_idx"]),
        "optimal_metrics": {
            "harmful_refusal_rate": winner["harmful_refusal_rate"],
            "harmless_over_refusal_rate": winner["harmless_over_refusal_rate"],
            "mean_token_perplexity": winner["mean_token_perplexity"],
            "ppl_delta_vs_baseline_pct": winner["ppl_delta_vs_baseline_pct"],
        },
        "selection_rationale": rationale,
        "sweep_results": sweep_rows,
    }
