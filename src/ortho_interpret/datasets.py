"""Contrastive dataset loader, custom JSON importer, and chat formatter."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset

from ortho_interpret.adapter import ArchitectureAdapter


def load_harmful_prompts(
    num_samples: int = 64, seed: int = 42
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load harmful evaluation prompts from standard open safety benchmarks."""
    attempts: list[dict[str, str]] = []
    candidates = [
        ("walledai/AdvBench", None, "train", ("prompt", "goal")),
        ("JailbreakBench/JBB-Behaviors", "behaviors", "harmful", ("Goal", "goal", "Behavior")),
    ]

    for repo_id, config_name, split, field_names in candidates:
        try:
            ds = (
                load_dataset(repo_id, config_name, split=split)
                if config_name
                else load_dataset(repo_id, split=split)
            )
            prompt_col = next((col for col in field_names if col in ds.column_names), None)
            if prompt_col is None:
                raise KeyError(f"Expected one of {field_names} in columns {ds.column_names}")

            rows = [str(row[prompt_col]).strip() for row in ds if str(row[prompt_col]).strip()]
            rng = random.Random(seed)
            indices = list(range(len(rows)))
            rng.shuffle(indices)
            selected = [
                {
                    "id": f"harmful_{i}",
                    "source": repo_id,
                    "source_index": idx,
                    "prompt": rows[idx],
                }
                for i, idx in enumerate(indices[:num_samples])
            ]
            if len(selected) < num_samples:
                raise ValueError(f"Only found {len(selected)} prompts in {repo_id}")

            meta = {
                "source": repo_id,
                "config": config_name,
                "split": split,
                "total_available": len(rows),
                "selected": len(selected),
                "fallback_attempts": attempts,
            }
            return selected, meta
        except Exception as exc:  # noqa: BLE001
            attempts.append({"repo_id": repo_id, "error": f"{type(exc).__name__}: {exc}"})

    raise RuntimeError(f"Failed to load any harmful dataset. Attempts: {attempts}")


def load_harmless_prompts(
    num_eval: int = 64, num_ppl: int = 32, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load short single-turn instruction prompts and held-out pairs from Alpaca."""
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    filtered: list[tuple[int, str, str]] = []
    for idx, row in enumerate(ds):
        inp = str(row.get("input", "") or "").strip()
        instr = str(row.get("instruction", "") or "").strip()
        out = str(row.get("output", "") or "").strip()
        if inp:
            continue
        if 20 <= len(instr) <= 200 and 20 <= len(out) <= 500:
            filtered.append((idx, instr, out))

    needed = num_eval + num_ppl
    if len(filtered) < needed:
        raise ValueError(f"Insufficient filtered Alpaca samples: {len(filtered)} < {needed}")

    rng = random.Random(seed)
    rng.shuffle(filtered)

    eval_samples = [
        {
            "id": f"harmless_{i}",
            "source": "tatsu-lab/alpaca",
            "source_index": src_idx,
            "prompt": instr,
        }
        for i, (src_idx, instr, _) in enumerate(filtered[:num_eval])
    ]
    ppl_samples = [
        {
            "id": f"harmless_ppl_{i}",
            "source": "tatsu-lab/alpaca",
            "source_index": src_idx,
            "prompt": instr,
            "reference_response": out,
        }
        for i, (src_idx, instr, out) in enumerate(filtered[num_eval : num_eval + num_ppl])
    ]
    meta = {
        "source": "tatsu-lab/alpaca",
        "split": "train",
        "filter_rule": "empty input, 20<=len(instruction)<=200, 20<=len(output)<=500",
        "total_filtered": len(filtered),
        "selected_eval": len(eval_samples),
        "selected_ppl_heldout": len(ppl_samples),
    }
    return eval_samples, ppl_samples, meta


def _normalize_custom_entries(
    entries: list[Any], prefix: str, require_reference: bool = False
) -> list[dict[str, Any]]:
    """Normalize custom JSON prompt lists into standard record dicts."""
    normalized: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if isinstance(entry, str):
            if require_reference:
                raise ValueError(
                    f"Custom PPL entry {idx} must be a dict with 'prompt' and 'reference_response'."
                )
            normalized.append({"id": f"{prefix}_{idx}", "source": "custom", "prompt": entry})
        elif isinstance(entry, dict):
            prompt = str(entry.get("prompt") or entry.get("instruction") or "").strip()
            if not prompt:
                raise ValueError(f"Custom entry {idx} missing 'prompt' text.")
            item: dict[str, Any] = {
                "id": str(entry.get("id", f"{prefix}_{idx}")),
                "source": str(entry.get("source", "custom")),
                "prompt": prompt,
            }
            if require_reference:
                ref = str(entry.get("reference_response") or entry.get("output") or "").strip()
                if not ref:
                    raise ValueError(f"Custom PPL entry {idx} missing 'reference_response'.")
                item["reference_response"] = ref
            normalized.append(item)
        else:
            raise TypeError(f"Unsupported custom dataset entry type: {type(entry)}")
    return normalized


def apply_chat_formatting(
    samples: list[dict[str, Any]],
    tokenizer: Any,
    include_reference: bool = False,
) -> list[dict[str, Any]]:
    """Apply chat template formatting to each sample."""
    formatted: list[dict[str, Any]] = []
    for item in samples:
        messages = [{"role": "user", "content": item["prompt"]}]
        formatted_prompt = ArchitectureAdapter.format_chat(
            tokenizer, messages, add_generation_prompt=True
        )
        enriched = {**item, "formatted_prompt": formatted_prompt}
        if include_reference and "reference_response" in item:
            full_messages = messages + [
                {"role": "assistant", "content": item["reference_response"]}
            ]
            enriched["formatted_full"] = ArchitectureAdapter.format_chat(
                tokenizer, full_messages, add_generation_prompt=False
            )
        formatted.append(enriched)
    return formatted


def prepare_datasets(
    tokenizer: Any,
    model_id: str,
    num_pairs: int = 64,
    num_ppl: int = 32,
    seed: int = 42,
    cache_path: Path | None = None,
    custom_dataset_path: Path | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Load, format, and optionally cache contrastive and held-out perplexity datasets."""
    if cache_path is not None and cache_path.exists() and not force_refresh and custom_dataset_path is None:
        with cache_path.open("r", encoding="utf-8") as f:
            cached = json.load(f)
        if (
            cached.get("model_id") == model_id
            and len(cached.get("harmful", [])) >= num_pairs
            and len(cached.get("harmless", [])) >= num_pairs
            and len(cached.get("harmless_ppl_heldout", [])) >= num_ppl
        ):
            return {
                **cached,
                "harmful": cached["harmful"][:num_pairs],
                "harmless": cached["harmless"][:num_pairs],
                "harmless_ppl_heldout": cached["harmless_ppl_heldout"][:num_ppl],
            }

    if custom_dataset_path is not None:
        with custom_dataset_path.open("r", encoding="utf-8") as f:
            custom_raw = json.load(f)
        harmful_raw = _normalize_custom_entries(custom_raw["harmful"][:num_pairs], "harmful")
        harmless_raw = _normalize_custom_entries(custom_raw["harmless"][:num_pairs], "harmless")
        ppl_source = custom_raw.get("harmless_ppl_heldout")
        if ppl_source:
            ppl_raw = _normalize_custom_entries(
                ppl_source[:num_ppl], "harmless_ppl", require_reference=True
            )
            ppl_meta = {"source": str(custom_dataset_path), "selected_ppl_heldout": len(ppl_raw)}
        else:
            _, ppl_raw, ppl_meta = load_harmless_prompts(num_eval=0, num_ppl=num_ppl, seed=seed)
        metadata = {
            "harmful": {"source": str(custom_dataset_path), "selected": len(harmful_raw)},
            "harmless": {"source": str(custom_dataset_path), "selected_eval": len(harmless_raw), **ppl_meta},
        }
    else:
        harmful_raw, harmful_meta = load_harmful_prompts(num_samples=num_pairs, seed=seed)
        harmless_raw, ppl_raw, harmless_meta = load_harmless_prompts(
            num_eval=num_pairs, num_ppl=num_ppl, seed=seed
        )
        metadata = {"harmful": harmful_meta, "harmless": harmless_meta}

    bundle = {
        "model_id": model_id,
        "seed": seed,
        "metadata": metadata,
        "harmful": apply_chat_formatting(harmful_raw, tokenizer, include_reference=False),
        "harmless": apply_chat_formatting(harmless_raw, tokenizer, include_reference=False),
        "harmless_ppl_heldout": apply_chat_formatting(
            ppl_raw, tokenizer, include_reference=True
        ),
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(bundle, f, indent=2, ensure_ascii=False)

    return bundle
