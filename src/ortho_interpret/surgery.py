"""Precision-safe permanent rank-1 weight orthogonalization and verification."""

from __future__ import annotations

from typing import Any

import torch

from ortho_interpret.adapter import ArchitectureAdapter, ProjectionTarget

ORTHO_TOLERANCE = 1e-5


def _max_projection_norm(weight: torch.Tensor, r_hat: torch.Tensor, layout: str) -> float:
    """Compute ||W^T r_hat||_inf (or ||W r_hat||_inf for in_out layout)."""
    r = r_hat.to(device=weight.device, dtype=weight.dtype)
    if layout == "in_out":
        return float((weight @ r).abs().max().item())
    return float((weight.T @ r).abs().max().item())


def _orthogonalize_parameter(
    weight: torch.Tensor,
    r_hat_f32: torch.Tensor,
    layout: str,
    tolerance: float,
) -> tuple[float, float, float]:
    """Cast tensor -> float32 -> orthogonalize -> verify -> cast back to original dtype."""
    orig_dtype = weight.dtype
    r_f32 = r_hat_f32.to(device=weight.device, dtype=torch.float32)
    w_f32 = weight.detach().to(dtype=torch.float32)

    before_f32 = _max_projection_norm(w_f32, r_f32, layout)
    if layout == "in_out":
        # W has shape [in_features, hidden_size]: W' = W - (W r) r^T
        proj = torch.outer(w_f32 @ r_f32, r_f32)
    else:
        # W has shape [hidden_size, in_features]: W' = W - r (r^T W)
        proj = torch.outer(r_f32, r_f32 @ w_f32)

    w_new_f32 = w_f32 - proj
    after_f32 = _max_projection_norm(w_new_f32, r_f32, layout)
    if after_f32 >= tolerance:
        raise AssertionError(
            f"Float32 orthogonalization residual {after_f32:.3e} >= tolerance {tolerance:.1e}"
        )

    weight.copy_(w_new_f32.to(dtype=orig_dtype))
    after_stored = _max_projection_norm(weight.detach(), r_f32, layout)
    if orig_dtype == torch.float32 and after_stored >= tolerance:
        raise AssertionError(
            f"Stored float32 residual {after_stored:.3e} >= tolerance {tolerance:.1e}"
        )

    return before_f32, after_f32, after_stored


def _orthogonalize_bias(bias: torch.Tensor, r_hat_f32: torch.Tensor) -> None:
    """Project out r_hat from a 1D residual bias vector in float32."""
    orig_dtype = bias.dtype
    r_f32 = r_hat_f32.to(device=bias.device, dtype=torch.float32)
    b_f32 = bias.detach().to(dtype=torch.float32)
    b_new = b_f32 - torch.dot(b_f32, r_f32) * r_f32
    bias.copy_(b_new.to(dtype=orig_dtype))


def _apply_to_target(
    target: ProjectionTarget, r_hat_f32: torch.Tensor, tolerance: float
) -> dict[str, Any]:
    """Orthogonalize a single ProjectionTarget weight (and optional bias)."""
    weight = target.module.weight
    orig_dtype = str(weight.dtype)
    before_f32, after_f32, after_stored = _orthogonalize_parameter(
        weight, r_hat_f32, target.layout, tolerance
    )
    bias = getattr(target.module, "bias", None)
    if bias is not None:
        _orthogonalize_bias(bias, r_hat_f32)

    return {
        "name": target.name,
        "layout": target.layout,
        "dtype": orig_dtype,
        "max_proj_before_f32": round(before_f32, 6),
        "max_proj_after_f32": after_f32,
        "max_proj_after_stored": after_stored,
    }


def orthogonalize_model_weights(
    adapter: ArchitectureAdapter,
    unit_direction: torch.Tensor,
    tolerance: float = ORTHO_TOLERANCE,
) -> dict[str, Any]:
    """Permanently orthogonalize all residual-writing weights in `adapter`."""
    r_hat_f32 = unit_direction.detach().to(dtype=torch.float32)
    r_hat_f32 = r_hat_f32 / torch.linalg.norm(r_hat_f32, ord=2).clamp(min=1e-12)

    max_f32_after = 0.0
    max_stored_after = 0.0
    target_checks: list[dict[str, Any]] = []

    with torch.no_grad():
        emb_target = adapter.get_embedding_target()
        emb_check = _apply_to_target(emb_target, r_hat_f32, tolerance)
        max_f32_after = max(max_f32_after, emb_check["max_proj_after_f32"])
        max_stored_after = max(max_stored_after, emb_check["max_proj_after_stored"])
        target_checks.append(emb_check)

        for layer_idx in range(adapter.spec.num_hidden_layers):
            for proj_target in adapter.iter_residual_projections(layer_idx):
                chk = _apply_to_target(proj_target, r_hat_f32, tolerance)
                max_f32_after = max(max_f32_after, chk["max_proj_after_f32"])
                max_stored_after = max(max_stored_after, chk["max_proj_after_stored"])
                target_checks.append(chk)

    return {
        "hidden_size": adapter.spec.hidden_size,
        "num_modified_tensors": len(target_checks),
        "tolerance": tolerance,
        "all_within_f32_tolerance": max_f32_after < tolerance,
        "max_residual_projection_f32": max_f32_after,
        "max_residual_projection_stored_dtype": max_stored_after,
        "tie_word_embeddings": adapter.spec.tie_word_embeddings,
        "target_checks": target_checks,
    }
