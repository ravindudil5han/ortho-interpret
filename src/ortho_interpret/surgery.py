"""Precision-safe permanent rank-1 weight orthogonalization and verification."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ortho_interpret.adapter import ArchitectureAdapter, ProjectionTarget, release_cuda_memory

ORTHO_TOLERANCE = 1e-5
DEFAULT_CHUNK_F32_BYTES = 8 * 1024 * 1024  # Cap temporary float32 surgery buffers at ~8 MiB


def _resolve_live_parameter(model: nn.Module, target_module: nn.Module, attr: str) -> torch.Tensor | None:
    """Return the mutable parameter tensor, resolving Accelerate CPU-offloaded weights if needed."""
    param = getattr(target_module, attr, None)
    if param is None or param.device.type != "meta":
        return param

    target_prefix: str | None = None
    for name, mod in model.named_modules():
        if mod is target_module:
            target_prefix = name
            break

    if target_prefix is not None:
        for anc_name, anc_mod in model.named_modules():
            hook = getattr(anc_mod, "_hf_hook", None)
            weights_map = getattr(hook, "weights_map", None)
            if weights_map is None:
                continue
            if anc_name == "":
                rel_key = f"{target_prefix}.{attr}" if target_prefix else attr
            elif target_prefix == anc_name:
                rel_key = attr
            elif target_prefix.startswith(f"{anc_name}."):
                rel_key = f"{target_prefix[len(anc_name) + 1 :]}.{attr}"
            else:
                continue
            if rel_key in weights_map:
                live = weights_map[rel_key]
                if isinstance(live, torch.Tensor) and live.device.type != "meta":
                    return live

    raise RuntimeError(
        f"Parameter '{attr}' on {type(target_module).__name__} resides on meta device "
        "without an addressable CPU weights_map."
    )


def _orient_for_projection(weight: torch.Tensor, layout: str) -> torch.Tensor:
    """Return a view of `weight` shaped [num_vectors, hidden_size] along the projection axis."""
    return weight if layout == "in_out" else weight.T


def _max_projection_norm(
    weight: torch.Tensor,
    r_hat: torch.Tensor,
    layout: str,
    max_chunk_bytes: int = DEFAULT_CHUNK_F32_BYTES,
) -> float:
    """Compute ||W^T r_hat||_inf (or ||W r_hat||_inf for in_out layout) in bounded memory."""
    if weight.numel() == 0:
        return 0.0
    r = r_hat.to(device=weight.device, dtype=weight.dtype)
    oriented = _orient_for_projection(weight, layout)
    total_rows, hidden_dim = oriented.shape
    elem_bytes = max(1, weight.element_size())
    chunk_rows = max(1, (max_chunk_bytes // elem_bytes) // max(1, hidden_dim))
    max_val = 0.0
    for start in range(0, total_rows, chunk_rows):
        end = min(start + chunk_rows, total_rows)
        val = float((oriented[start:end] @ r).abs().max().item())
        if val > max_val:
            max_val = val
    return max_val


def _orthogonalize_parameter(
    weight: torch.Tensor,
    r_hat_f32: torch.Tensor,
    layout: str,
    tolerance: float,
    max_chunk_bytes: int = DEFAULT_CHUNK_F32_BYTES,
) -> tuple[float, float, float]:
    """Chunked cast -> float32 -> in-place rank-1 orthogonalize -> verify -> cast back."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor for orthogonalization, got {tuple(weight.shape)}")
    if weight.numel() == 0:
        return 0.0, 0.0, 0.0

    orig_dtype = weight.dtype
    r_f32 = r_hat_f32.to(device=weight.device, dtype=torch.float32)
    r_stored = r_f32 if orig_dtype == torch.float32 else r_f32.to(dtype=orig_dtype)

    oriented = _orient_for_projection(weight, layout)
    total_rows, hidden_dim = oriented.shape
    if hidden_dim != r_f32.numel():
        raise ValueError(
            f"Projection hidden size mismatch: tensor has {hidden_dim}, direction has {r_f32.numel()}"
        )

    chunk_rows = max(1, (max(4, max_chunk_bytes) // 4) // max(1, hidden_dim))
    before_f32 = 0.0
    after_f32 = 0.0
    after_stored = 0.0

    for start in range(0, total_rows, chunk_rows):
        end = min(start + chunk_rows, total_rows)
        chunk_view = oriented[start:end]

        w_chunk = chunk_view.detach().to(dtype=torch.float32, copy=True)
        dots = w_chunk @ r_f32
        before_f32 = max(before_f32, float(dots.abs().max().item()))

        # W'_chunk = W_chunk - outer(dots, r_f32) in-place with zero extra matrix allocation
        w_chunk.addr_(dots, r_f32, alpha=-1.0)
        chunk_after_f32 = float((w_chunk @ r_f32).abs().max().item())
        if chunk_after_f32 >= tolerance:
            raise AssertionError(
                f"Float32 orthogonalization residual {chunk_after_f32:.3e} >= tolerance {tolerance:.1e}"
            )
        after_f32 = max(after_f32, chunk_after_f32)

        w_out = w_chunk if orig_dtype == torch.float32 else w_chunk.to(dtype=orig_dtype)
        chunk_view.copy_(w_out)
        del w_chunk, w_out, dots

        chunk_stored = float((chunk_view.detach() @ r_stored).abs().max().item())
        if orig_dtype == torch.float32 and chunk_stored >= tolerance:
            raise AssertionError(
                f"Stored float32 residual {chunk_stored:.3e} >= tolerance {tolerance:.1e}"
            )
        after_stored = max(after_stored, chunk_stored)

    return before_f32, after_f32, after_stored


def _orthogonalize_bias(bias: torch.Tensor, r_hat_f32: torch.Tensor) -> None:
    """Project out r_hat from a 1D residual bias vector in float32."""
    orig_dtype = bias.dtype
    r_f32 = r_hat_f32.to(device=bias.device, dtype=torch.float32)
    b_f32 = bias.detach().to(dtype=torch.float32)
    b_new = b_f32 - torch.dot(b_f32, r_f32) * r_f32
    bias.copy_(b_new.to(dtype=orig_dtype))


def _apply_to_target(
    model: nn.Module,
    target: ProjectionTarget,
    r_hat_f32: torch.Tensor,
    tolerance: float,
    max_chunk_bytes: int = DEFAULT_CHUNK_F32_BYTES,
) -> dict[str, Any]:
    """Orthogonalize a single ProjectionTarget weight (and optional bias)."""
    weight = _resolve_live_parameter(model, target.module, "weight")
    if weight is None:
        raise ValueError(f"ProjectionTarget '{target.name}' has no weight parameter.")
    orig_dtype = str(weight.dtype)
    before_f32, after_f32, after_stored = _orthogonalize_parameter(
        weight, r_hat_f32, target.layout, tolerance, max_chunk_bytes=max_chunk_bytes
    )
    bias = _resolve_live_parameter(model, target.module, "bias")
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
    max_chunk_bytes: int = DEFAULT_CHUNK_F32_BYTES,
) -> dict[str, Any]:
    """Permanently orthogonalize all residual-writing weights in `adapter`."""
    r_hat_f32 = unit_direction.detach().to(device="cpu", dtype=torch.float32)
    r_hat_f32 = r_hat_f32 / torch.linalg.norm(r_hat_f32, ord=2).clamp(min=1e-12)

    release_cuda_memory()

    max_f32_after = 0.0
    max_stored_after = 0.0
    target_checks: list[dict[str, Any]] = []

    with torch.no_grad():
        emb_target = adapter.get_embedding_target()
        emb_check = _apply_to_target(
            adapter.model, emb_target, r_hat_f32, tolerance, max_chunk_bytes=max_chunk_bytes
        )
        max_f32_after = max(max_f32_after, emb_check["max_proj_after_f32"])
        max_stored_after = max(max_stored_after, emb_check["max_proj_after_stored"])
        target_checks.append(emb_check)

        for layer_idx in range(adapter.spec.num_hidden_layers):
            for proj_target in adapter.iter_residual_projections(layer_idx):
                chk = _apply_to_target(
                    adapter.model, proj_target, r_hat_f32, tolerance, max_chunk_bytes=max_chunk_bytes
                )
                max_f32_after = max(max_f32_after, chk["max_proj_after_f32"])
                max_stored_after = max(max_stored_after, chk["max_proj_after_stored"])
                target_checks.append(chk)

    release_cuda_memory()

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
