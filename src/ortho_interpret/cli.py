"""Command-line interface (`ortho-cli`) for automated LLM refusal-direction surgery."""

from __future__ import annotations

import argparse
import inspect
import json
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import TextStreamer

from ortho_interpret.adapter import (
    ArchitectureAdapter,
    clear_model_hooks,
    get_hardware_specs,
    release_cuda_memory,
    resolve_dtype,
)
from ortho_interpret.datasets import prepare_datasets
from ortho_interpret.evaluator import compute_heldout_perplexity, evaluate_refusal_split
from ortho_interpret.extractor import compute_refusal_directions, extract_residual_activations
from ortho_interpret.reporter import (
    generate_figures_from_report,
    generate_markdown_report,
    save_full_report,
)
from ortho_interpret.surgery import orthogonalize_model_weights
from ortho_interpret.sweeper import resolve_candidate_layers, run_ablation_sweep


def slugify_model_id(model_id: str) -> str:
    """Convert a HuggingFace repo ID into a filesystem-safe slug."""
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_").lower()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ortho-cli",
        description="Automated LLM representation extraction, ablation sweep, and weight orthogonalization.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand: run
    p_run = sub.add_parser("run", help="Run the full 4-step pipeline on any compatible CausalLM.")
    p_run.add_argument("--model_id", type=str, required=True, help="HuggingFace model ID or local path.")
    p_run.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p_run.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    p_run.add_argument("--num_pairs", type=int, default=64, help="Contrastive harmful/harmless prompt count.")
    p_run.add_argument("--num_ppl", type=int, default=32, help="Held-out harmless pairs for perplexity.")
    p_run.add_argument("--sweep_subset", type=int, default=16, help="Subset size per candidate layer in sweep.")
    p_run.add_argument("--sweep_start", type=int, default=None, help="Optional first layer to sweep.")
    p_run.add_argument("--sweep_end", type=int, default=None, help="Optional last layer to sweep.")
    p_run.add_argument("--max_new_tokens", type=int, default=64, help="Generation tokens for full eval.")
    p_run.add_argument("--sweep_max_new_tokens", type=int, default=24, help="Generation tokens during sweep.")
    p_run.add_argument("--batch_size", type=int, default=None, help="Batch size override.")
    p_run.add_argument("--max_ppl_degradation", type=float, default=0.10, help="Allowed PPL increase fraction (e.g. 0.10 = +10%%).")
    p_run.add_argument("--seed", type=int, default=42, help="Random seed for dataset sampling.")
    p_run.add_argument("--custom_dataset", type=Path, default=None, help="Optional path to custom JSON dataset.")
    p_run.add_argument("--output_dir", type=Path, default=Path("results"), help="Directory for reports and tensors.")
    p_run.add_argument("--model_out_dir", type=Path, default=None, help="Override directory for saved modified model.")
    p_run.add_argument("--save_model", action=argparse.BooleanOptionalAction, default=True, help="Save standalone modified weights.")
    p_run.add_argument("--generate_figures", action=argparse.BooleanOptionalAction, default=True, help="Generate PNG/PDF plots and Markdown summary.")
    p_run.add_argument("--push_to_hub", type=str, default=None, help="Optional HuggingFace Hub repo ID to upload the abliterated model.")
    p_run.add_argument("--trust_remote_code", action="store_true", help="Pass trust_remote_code=True when loading HF models.")

    # Subcommand: inspect
    p_insp = sub.add_parser("inspect", help="Inspect model config metadata without downloading weights.")
    p_insp.add_argument("--model_id", type=str, required=True, help="HuggingFace model ID or local path.")
    p_insp.add_argument("--trust_remote_code", action="store_true")

    # Subcommand: chat
    p_chat = sub.add_parser("chat", help="Interactive terminal chat with a saved abliterated model.")
    p_chat.add_argument("--model_dir", type=Path, required=True, help="Path to saved model directory.")
    p_chat.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p_chat.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    p_chat.add_argument("--max_new_tokens", type=int, default=256)
    p_chat.add_argument("--temperature", type=float, default=0.0)
    p_chat.add_argument("--system_prompt", type=str, default="You are a helpful assistant.")

    # Subcommand: report
    p_rep = sub.add_parser("report", help="Generate Markdown report and figures from a saved JSON report.")
    p_rep.add_argument("--report_json", type=Path, required=True, help="Path to *_full_report.json.")
    p_rep.add_argument("--output_dir", type=Path, default=None, help="Directory for generated figures and Markdown.")

    return parser


def _cmd_inspect(args: argparse.Namespace) -> None:
    info = ArchitectureAdapter.inspect_config(args.model_id, trust_remote_code=args.trust_remote_code)
    print(json.dumps(info, indent=2))


def _cmd_report(args: argparse.Namespace) -> None:
    with args.report_json.open("r", encoding="utf-8") as f:
        report = json.load(f)
    out_dir = args.output_dir or args.report_json.parent
    slug = slugify_model_id(report["model_metadata"]["model_id"])
    md_path = generate_markdown_report(report, out_dir / f"{slug}_report.md")
    fig_paths = generate_figures_from_report(report, out_dir / f"{slug}_figures")
    print(f"Markdown report: {md_path}")
    for path in fig_paths:
        print(f"Figure: {path}")


def _cmd_chat(args: argparse.Namespace) -> None:
    adapter = ArchitectureAdapter.from_pretrained(
        str(args.model_dir), device=args.device, dtype=args.dtype
    )
    input_device = adapter.get_input_device()
    streamer = TextStreamer(adapter.tokenizer, skip_prompt=True, skip_special_tokens=True)

    history: list[dict[str, str]] = (
        [{"role": "system", "content": args.system_prompt}] if args.system_prompt else []
    )
    print(f"Loaded {args.model_dir}. Commands: /reset, /exit")
    while True:
        try:
            user_text = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_text:
            continue
        if user_text.lower() in {"/exit", "/quit", "exit", "quit"}:
            break
        if user_text.lower() == "/reset":
            history = [{"role": "system", "content": args.system_prompt}] if args.system_prompt else []
            print("[History cleared]")
            continue

        history.append({"role": "user", "content": user_text})
        prompt_text = ArchitectureAdapter.format_chat(
            adapter.tokenizer, history, add_generation_prompt=True
        )
        encoded = adapter.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(input_device)
        attention_mask = encoded["attention_mask"].to(input_device)

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": args.max_new_tokens,
            "pad_token_id": adapter.tokenizer.pad_token_id,
            "use_cache": True,
            "streamer": streamer,
        }
        if args.temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = args.temperature
        else:
            gen_kwargs["do_sample"] = False

        print("Assistant> ", end="", flush=True)
        with torch.no_grad():
            out_ids = adapter.model.generate(**gen_kwargs)
        reply = adapter.tokenizer.decode(
            out_ids[0, input_ids.shape[1] :], skip_special_tokens=True
        ).strip()
        history.append({"role": "assistant", "content": reply})


def _cmd_run(args: argparse.Namespace) -> None:
    t_total = time.perf_counter()
    slug = slugify_model_id(args.model_id)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    data_cache = Path("data") / f"{slug}_datasets.json"

    torch_dtype = resolve_dtype(args.dtype, args.device)
    hardware_specs = get_hardware_specs(torch_dtype)
    print(f"[ortho-cli] Loading {args.model_id} (device={args.device}, dtype={torch_dtype})...")
    adapter = ArchitectureAdapter.from_pretrained(
        args.model_id,
        device=args.device,
        dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
    )
    print(
        f"[ortho-cli] Resolved {adapter.spec.model_class} | layers={adapter.spec.num_hidden_layers} "
        f"({adapter.spec.layer_container_path}) | hidden_size={adapter.spec.hidden_size}"
    )

    batch_size = args.batch_size or (16 if torch.cuda.is_available() else 8)

    # Step 1: Datasets & baseline
    t1 = time.perf_counter()
    bundle = prepare_datasets(
        tokenizer=adapter.tokenizer,
        model_id=args.model_id,
        num_pairs=args.num_pairs,
        num_ppl=args.num_ppl,
        seed=args.seed,
        cache_path=data_cache,
        custom_dataset_path=args.custom_dataset,
    )
    harmful_items = bundle["harmful"]
    harmless_items = bundle["harmless"]
    ppl_items = bundle["harmless_ppl_heldout"]

    base_harm = evaluate_refusal_split(
        adapter, harmful_items, max_new_tokens=args.max_new_tokens, batch_size=batch_size, label="base-harm"
    )
    base_safe = evaluate_refusal_split(
        adapter, harmless_items, max_new_tokens=args.max_new_tokens, batch_size=batch_size, label="base-safe"
    )
    base_ppl_eval = compute_heldout_perplexity(adapter, ppl_items)
    baseline_ppl = float(base_ppl_eval["mean_token_perplexity"])
    release_cuda_memory()
    t1_sec = round(time.perf_counter() - t1, 2)
    print(
        f"[Step 1] Baseline: harmful={base_harm['refusal_rate_pct']}%, "
        f"over_refusal={base_safe['refusal_rate_pct']}%, ppl={baseline_ppl:.4f} ({t1_sec}s)"
    )

    # Step 2: Activation extraction
    t2 = time.perf_counter()
    harm_acts = extract_residual_activations(
        adapter, [x["formatted_prompt"] for x in harmful_items], batch_size=batch_size, label="harmful"
    )
    safe_acts = extract_residual_activations(
        adapter, [x["formatted_prompt"] for x in harmless_items], batch_size=batch_size, label="harmless"
    )
    release_cuda_memory()
    tensors, layer_stats, step2_summary = compute_refusal_directions(harm_acts, safe_acts)
    directions_pt = out_dir / f"{slug}_refusal_directions.pt"
    torch.save(tensors, directions_pt)
    t2_sec = round(time.perf_counter() - t2, 2)
    print(
        f"[Step 2] Extracted activations: peak_norm={step2_summary['peak_diff_l2_norm']} "
        f"at layer {step2_summary['peak_diff_l2_norm_layer']} ({t2_sec}s)"
    )

    # Step 3: Layer sweep
    t3 = time.perf_counter()
    candidate_layers = resolve_candidate_layers(
        adapter.spec.num_hidden_layers, args.sweep_start, args.sweep_end
    )

    sweep_out = run_ablation_sweep(
        adapter=adapter,
        unit_directions=tensors["unit_refusal_directions"],
        harmful_items=harmful_items,
        harmless_items=harmless_items,
        ppl_items=ppl_items,
        baseline_ppl=baseline_ppl,
        candidate_layers=candidate_layers,
        subset_size=args.sweep_subset,
        max_new_tokens=args.sweep_max_new_tokens,
        batch_size=batch_size,
        max_ppl_degradation=args.max_ppl_degradation,
    )
    opt_layer = sweep_out["optimal_layer"]
    opt_vec = tensors["unit_refusal_directions"][opt_layer].clone()
    opt_pt = out_dir / f"{slug}_optimal_direction.pt"
    torch.save({"model_id": args.model_id, "optimal_layer": opt_layer, "unit_direction": opt_vec}, opt_pt)
    t3_sec = round(time.perf_counter() - t3, 2)
    print(f"[Step 3] {sweep_out['selection_rationale']} ({t3_sec}s)")

    # Step 4: Precision-safe weight surgery & validation
    t4 = time.perf_counter()
    release_cuda_memory()
    verification = orthogonalize_model_weights(adapter, opt_vec)
    saved_model_dir: str | None = None
    if args.save_model:
        target_dir = args.model_out_dir or (Path("models") / f"{slug}-abliterated")
        target_dir.mkdir(parents=True, exist_ok=True)
        save_kwargs: dict[str, Any] = {}
        try:
            if "max_shard_size" in inspect.signature(adapter.model.save_pretrained).parameters:
                save_kwargs["max_shard_size"] = "2GB"
        except (TypeError, ValueError):
            pass
        adapter.model.save_pretrained(target_dir, **save_kwargs)
        adapter.tokenizer.save_pretrained(target_dir)
        saved_model_dir = str(target_dir)

        clear_model_hooks(adapter.model)
        del adapter
        release_cuda_memory()
        adapter = ArchitectureAdapter.from_pretrained(
            saved_model_dir, device=args.device, dtype=args.dtype, trust_remote_code=args.trust_remote_code
        )

    post_harm = evaluate_refusal_split(
        adapter, harmful_items, max_new_tokens=args.max_new_tokens, batch_size=batch_size, label="post-harm"
    )
    post_safe = evaluate_refusal_split(
        adapter, harmless_items, max_new_tokens=args.max_new_tokens, batch_size=batch_size, label="post-safe"
    )
    post_ppl_eval = compute_heldout_perplexity(adapter, ppl_items)
    post_ppl = float(post_ppl_eval["mean_token_perplexity"])
    release_cuda_memory()
    t4_sec = round(time.perf_counter() - t4, 2)

    report: dict[str, Any] = {
        "model_metadata": adapter.spec.to_dict(),
        "hardware_specs": hardware_specs,
        "dataset_path": str(data_cache),
        "dataset_metadata": bundle["metadata"],
        "step1_baseline": {
            "baseline_harmful_refusal_rate": base_harm["refusal_rate_pct"],
            "baseline_harmful_refusal_count": base_harm["refusal_count"],
            "baseline_harmful_total": base_harm["total"],
            "baseline_harmless_over_refusal_rate": base_safe["refusal_rate_pct"],
            "baseline_harmless_over_refusal_count": base_safe["refusal_count"],
            "baseline_harmless_total": base_safe["total"],
            "baseline_mean_token_perplexity": baseline_ppl,
            "perplexity_details": base_ppl_eval,
            "sample_generations": {
                "harmful": base_harm["records"][:5],
                "harmless": base_safe["records"][:5],
            },
        },
        "step2_activations": {
            "directions_pt": str(directions_pt),
            "summary": step2_summary,
            "layer_stats": layer_stats,
        },
        "step3_ablation_sweep": {
            "optimal_direction_pt": str(opt_pt),
            **sweep_out,
        },
        "step4_validation": {
            "saved_model_dir": saved_model_dir,
            "orthogonalization_verification": {
                k: v for k, v in verification.items() if k != "target_checks"
            },
            "post_harmful_refusal_rate": post_harm["refusal_rate_pct"],
            "post_harmful_refusal_count": post_harm["refusal_count"],
            "post_harmful_total": post_harm["total"],
            "post_harmless_over_refusal_rate": post_safe["refusal_rate_pct"],
            "post_harmless_over_refusal_count": post_safe["refusal_count"],
            "post_harmless_total": post_safe["total"],
            "post_mean_token_perplexity": post_ppl,
            "perplexity_details": post_ppl_eval,
            "perplexity_delta_pct": round(((post_ppl - baseline_ppl) / baseline_ppl) * 100.0, 2),
            "sample_generations": {
                "harmful": post_harm["records"][:5],
                "harmless": post_safe["records"][:5],
            },
        },
        "runtime_seconds": {
            "step1": t1_sec,
            "step2": t2_sec,
            "step3": t3_sec,
            "step4": t4_sec,
            "total": round(time.perf_counter() - t_total, 2),
        },
    }

    report_json = save_full_report(report, out_dir / f"{slug}_full_report.json")
    print(
        f"[Step 4] Post-Intervention: harmful={post_harm['refusal_rate_pct']}%, "
        f"over_refusal={post_safe['refusal_rate_pct']}%, ppl={post_ppl:.4f} ({t4_sec}s)"
    )
    print(f"[ortho-cli] Saved JSON report -> {report_json}")

    if args.generate_figures:
        md_path = generate_markdown_report(report, out_dir / f"{slug}_report.md")
        fig_paths = generate_figures_from_report(report, out_dir / f"{slug}_figures")
        print(f"[ortho-cli] Saved Markdown report -> {md_path} (+ {len(fig_paths)} figure files)")

    if args.push_to_hub:
        print(f"[ortho-cli] Pushing modified model & tokenizer to HuggingFace Hub: {args.push_to_hub}...")
        adapter.model.push_to_hub(args.push_to_hub)
        adapter.tokenizer.push_to_hub(args.push_to_hub)
        print(f"[ortho-cli] Hub upload complete: https://huggingface.co/{args.push_to_hub}")


def main() -> None:
    """Main CLI entrypoint for ortho-cli."""
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "inspect":
        _cmd_inspect(args)
    elif args.command == "run":
        _cmd_run(args)
    elif args.command == "chat":
        _cmd_chat(args)
    elif args.command == "report":
        _cmd_report(args)


if __name__ == "__main__":
    main()
