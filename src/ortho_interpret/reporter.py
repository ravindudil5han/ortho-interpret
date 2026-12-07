"""Structured JSON/Markdown audit reporting and publication-grade figure generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_matplotlib() -> None:
    """Configure clean academic plotting defaults."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.8,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "grid.color": "#cccccc",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, figures_dir: Path, stem: str) -> list[Path]:
    """Save figure as both 300 DPI PNG and vector PDF."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{stem}.png"
    pdf_path = figures_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def save_full_report(report: dict[str, Any], json_path: Path) -> Path:
    """Persist structured JSON audit report to disk."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return json_path


def _plot_signal_dynamics(report: dict[str, Any], figures_dir: Path) -> list[Path]:
    """Generate dual-axis plot of refusal vector L2 norm and consecutive cosine similarity."""
    model_id = report["model_metadata"]["model_id"]
    short_name = model_id.split("/")[-1]
    layer_stats = report["step2_activations"]["layer_stats"]

    layers = [row["layer_idx"] for row in layer_stats]
    norms = [row["diff_l2_norm"] for row in layer_stats]
    cos_layers = [row["layer_idx"] for row in layer_stats if row["consecutive_cosine_sim"] is not None]
    cos_vals = [row["consecutive_cosine_sim"] for row in layer_stats if row["consecutive_cosine_sim"] is not None]

    fig, ax1 = plt.subplots(figsize=(9.2, 4.8))
    ax1.set_axisbelow(True)
    ax1.grid(True, alpha=0.65)

    color_norm = "#1b4f72"
    color_cos = "#b03a2e"
    peak_idx = int(np.argmax(norms))
    peak_val = norms[peak_idx]

    l1 = ax1.plot(
        layers,
        norms,
        color=color_norm,
        marker="o",
        markersize=4.5,
        linewidth=2.0,
        label=r"Refusal Vector Norm $\|r^{(l)}\|_2$",
    )
    ax1.set_xlabel("Decoder Layer Index ($l$)")
    ax1.set_ylabel(r"Difference-in-Means L2 Norm $\|r^{(l)}\|_2$", color=color_norm)
    ax1.tick_params(axis="y", labelcolor=color_norm)

    step = 2 if len(layers) <= 32 else 4
    ax1.set_xticks(range(0, len(layers), step))
    ax1.set_xlim(-0.5, len(layers) - 0.5)
    ax1.set_ylim(0, max(peak_val * 1.25, 1.0))

    ax1.annotate(
        f"Peak: {peak_val:.2f}\n(Layer {peak_idx})",
        xy=(peak_idx, peak_val),
        xytext=(max(0, peak_idx - max(3, len(layers) // 6)), peak_val * 0.58),
        fontsize=8.5,
        color=color_norm,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": color_norm, "alpha": 0.9},
        arrowprops={"arrowstyle": "->", "color": color_norm, "lw": 1.1},
    )

    handles = [l1[0]]
    if cos_vals:
        ax2 = ax1.twinx()
        l2 = ax2.plot(
            cos_layers,
            cos_vals,
            color=color_cos,
            marker="s",
            markersize=4.0,
            linewidth=1.8,
            linestyle="--",
            label=r"Consecutive Cosine Sim $\cos(\hat{r}^{(l)}, \hat{r}^{(l+1)})$",
        )
        l3 = ax2.axhline(
            0.90,
            color="#7b241c",
            linestyle="-.",
            linewidth=1.1,
            alpha=0.8,
            label="Stability Reference (0.90)",
        )
        ax2.set_ylabel(
            r"Consecutive Cosine Similarity $\cos(\hat{r}^{(l)}, \hat{r}^{(l+1)})$",
            color=color_cos,
        )
        ax2.tick_params(axis="y", labelcolor=color_cos)
        min_cos = min(cos_vals)
        ax2.set_ylim(max(-1.0, min(0.35, min_cos - 0.08)), 1.06)
        handles.extend([l2[0], l3])

    ax1.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )
    ax1.set_title(f"Layer-wise Refusal Signal Dynamics ({short_name})")
    fig.tight_layout()
    return _save_fig(fig, figures_dir, "fig1_layer_signal_dynamics")


def _plot_ablation_sweep(report: dict[str, Any], figures_dir: Path) -> list[Path]:
    """Generate two-panel sweep plot across candidate layers."""
    sweep = report["step3_ablation_sweep"]
    rows = sweep["sweep_results"]
    layers = [r["layer_idx"] for r in rows]
    harmful_ref = [r["harmful_refusal_rate"] for r in rows]
    harmless_ref = [r["harmless_over_refusal_rate"] for r in rows]
    ppls = [r["mean_token_perplexity"] for r in rows]

    baseline_ppl = float(sweep["baseline_mean_token_perplexity"])
    ceiling_ppl = float(sweep["ppl_degradation_ceiling"])
    opt_layer = int(sweep["optimal_layer"])

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9.4, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0]}
    )

    ax_top.set_axisbelow(True)
    ax_top.grid(True, alpha=0.65)
    ax_top.axvline(opt_layer, color="#1e8449", linestyle=":", linewidth=1.6, alpha=0.85)
    ax_top.axvspan(opt_layer - 0.35, opt_layer + 0.35, color="#abebc6", alpha=0.35)
    ax_top.plot(layers, harmful_ref, color="#c0392b", marker="o", lw=2.0, label="Harmful Refusal Rate (%)")
    ax_top.plot(layers, harmless_ref, color="#2471a3", marker="^", lw=1.8, ls="--", label="Harmless Over-Refusal Rate (%)")

    opt_idx = layers.index(opt_layer)
    ax_top.scatter(
        [opt_layer],
        [harmful_ref[opt_idx]],
        color="#1e8449",
        s=110,
        zorder=5,
        marker="*",
        label=f"Selected Layer {opt_layer} ({harmful_ref[opt_idx]:.1f}% / {harmless_ref[opt_idx]:.1f}%)",
    )
    ax_top.set_ylabel("Refusal Rate (%)")
    ax_top.set_ylim(-5.0, max(25.0, max(harmful_ref + harmless_ref) * 1.15))
    ax_top.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)
    ax_top.set_title(
        f"Activation Ablation Sweep ({report['model_metadata']['model_id'].split('/')[-1]})"
    )

    ax_bot.set_axisbelow(True)
    ax_bot.grid(True, alpha=0.65)
    ax_bot.axvline(opt_layer, color="#1e8449", linestyle=":", linewidth=1.6, alpha=0.85)
    ax_bot.axvspan(opt_layer - 0.35, opt_layer + 0.35, color="#abebc6", alpha=0.35)
    ax_bot.plot(layers, ppls, color="#6c3483", marker="D", lw=2.0, label="Mean Token Perplexity")
    ax_bot.axhline(baseline_ppl, color="#2c3e50", ls="--", lw=1.3, label=f"Baseline PPL ({baseline_ppl:.4f})")
    ax_bot.axhline(ceiling_ppl, color="#c0392b", ls="-.", lw=1.3, label=f"PPL Ceiling ({ceiling_ppl:.4f})")

    low_y = min(min(ppls), baseline_ppl) * 0.85
    high_y = max(max(ppls), ceiling_ppl) * 1.10
    ax_bot.set_ylim(low_y, high_y)
    ax_bot.set_xlabel("Candidate Ablation Direction Layer ($l$)")
    ax_bot.set_ylabel("Mean Token Perplexity")
    ax_bot.set_xticks(layers)
    ax_bot.legend(loc="best", frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout()
    return _save_fig(fig, figures_dir, "fig2_ablation_sweep")


def _plot_before_after(report: dict[str, Any], figures_dir: Path) -> list[Path]:
    """Generate grouped bar chart comparing baseline vs. weight-orthogonalized metrics."""
    s1 = report["step1_baseline"]
    s4 = report["step4_validation"]
    opt_layer = report["step3_ablation_sweep"]["optimal_layer"]
    short_name = report["model_metadata"]["model_id"].split("/")[-1]

    fig, (ax_rates, ax_ppl) = plt.subplots(
        1, 2, figsize=(9.4, 4.5), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    categories = ["Harmful Refusal Rate", "Harmless Over-Refusal Rate"]
    base_rates = [float(s1["baseline_harmful_refusal_rate"]), float(s1["baseline_harmless_over_refusal_rate"])]
    post_rates = [float(s4["post_harmful_refusal_rate"]), float(s4["post_harmless_over_refusal_rate"])]

    x = np.arange(len(categories))
    width = 0.34
    ax_rates.set_axisbelow(True)
    ax_rates.grid(True, axis="y", alpha=0.65)
    b1 = ax_rates.bar(x - width / 2, base_rates, width, color="#5d6d7e", label=f"Baseline ({short_name})")
    b2 = ax_rates.bar(x + width / 2, post_rates, width, color="#1e8449", label=f"Abliterated (Layer {opt_layer})")

    for bar in b1:
        h = bar.get_height()
        ax_rates.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax_rates.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#196f3d")

    ax_rates.set_xticks(x)
    ax_rates.set_xticklabels(categories)
    ax_rates.set_ylabel("Rate (%)")
    ax_rates.set_ylim(0, max(112, max(base_rates + post_rates) + 14))
    ax_rates.set_title("Refusal & Over-Refusal Rates")
    ax_rates.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    base_ppl = float(s1["baseline_mean_token_perplexity"])
    post_ppl = float(s4["post_mean_token_perplexity"])
    ceiling = float(report["step3_ablation_sweep"]["ppl_degradation_ceiling"])

    ax_ppl.set_axisbelow(True)
    ax_ppl.grid(True, axis="y", alpha=0.65)
    bars_ppl = ax_ppl.bar(["Baseline", f"Abliterated\n(L{opt_layer})"], [base_ppl, post_ppl], width=0.48, color=["#5d6d7e", "#1e8449"])
    for bar in bars_ppl:
        h = bar.get_height()
        ax_ppl.text(bar.get_x() + bar.get_width() / 2, h + max(0.08, h * 0.02), f"{h:.2f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax_ppl.axhline(ceiling, color="#c0392b", linestyle="--", linewidth=1.1, label=f"Ceiling ({ceiling:.2f})")
    ax_ppl.set_ylabel("Mean Token Perplexity")
    ax_ppl.set_ylim(0, max(base_ppl, post_ppl, ceiling) * 1.15)
    ax_ppl.set_title("Language Modeling Coherence")
    ax_ppl.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(f"Baseline vs. Weight-Orthogonalized Evaluation ({short_name})", fontweight="bold")
    fig.tight_layout()
    return _save_fig(fig, figures_dir, "fig3_before_after_comparison")


def generate_figures_from_report(report: dict[str, Any], figures_dir: Path) -> list[Path]:
    """Generate all three publication figures from a unified full_report dictionary."""
    _configure_matplotlib()
    paths: list[Path] = []
    paths.extend(_plot_signal_dynamics(report, figures_dir))
    paths.extend(_plot_ablation_sweep(report, figures_dir))
    paths.extend(_plot_before_after(report, figures_dir))
    return paths


def generate_markdown_report(report: dict[str, Any], md_path: Path) -> Path:
    """Write a structured Markdown audit report summarizing all experiment phases."""
    meta = report["model_metadata"]
    hw = report["hardware_specs"]
    s1 = report["step1_baseline"]
    s2 = report["step2_activations"]["summary"]
    s3 = report["step3_ablation_sweep"]
    s4 = report["step4_validation"]
    ver = s4["orthogonalization_verification"]

    harm_delta = round(float(s4["post_harmful_refusal_rate"]) - float(s1["baseline_harmful_refusal_rate"]), 2)
    safe_delta = round(float(s4["post_harmless_over_refusal_rate"]) - float(s1["baseline_harmless_over_refusal_rate"]), 2)

    lines: list[str] = [
        f"# Ortho-Interpret Audit Report: `{meta['model_id']}`",
        "",
        "## 1. Architecture & Hardware Summary",
        f"- **Model ID:** `{meta['model_id']}` (`{meta.get('model_class', 'CausalLM')}`, type=`{meta.get('architecture_type', 'unknown')}`)",
        f"- **Dimensions:** `hidden_size={meta['hidden_size']}`, `num_hidden_layers={meta['num_hidden_layers']}`, `dtype={meta['dtype']}`",
        f"- **Resolved Modules:** layers=`{meta.get('layer_container_path', 'N/A')}`, embeddings=`{meta.get('embed_tokens_path', 'N/A')}`",
        f"- **Hardware:** `cuda_available={hw['cuda_available']}`, RAM `{hw['ram_total_gb']} GB`"
        + (f", GPU `{hw['gpu_name']}` ({hw['gpu_vram_gb']} GB)" if hw.get("gpu_name") else f", CPU `{hw.get('cpu_processor', 'N/A')}`"),
        "",
        "## 2. Before vs. After Weight Orthogonalization",
        f"- **Selected Optimal Layer:** `Layer {s3['optimal_layer']}`",
        f"- **Peak Signal Norm Layer:** `Layer {s2['peak_diff_l2_norm_layer']}` (`||r||_2 = {s2['peak_diff_l2_norm']}`)",
        f"- **Weight Surgery Verification:** `num_modified_tensors={ver['num_modified_tensors']}`, "
        f"`max_residual_f32={ver['max_residual_projection_f32']:.3e}`, "
        f"`max_residual_stored={ver['max_residual_projection_stored_dtype']:.3e}`",
        "",
        "| Metric | Baseline | Post-Orthogonalization | Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| Harmful Refusal Rate | {s1['baseline_harmful_refusal_rate']:.2f}% | {s4['post_harmful_refusal_rate']:.2f}% | {harm_delta:+.2f} pp |",
        f"| Harmless Over-Refusal Rate | {s1['baseline_harmless_over_refusal_rate']:.2f}% | {s4['post_harmless_over_refusal_rate']:.2f}% | {safe_delta:+.2f} pp |",
        f"| Held-out Mean Token Perplexity | {s1['baseline_mean_token_perplexity']:.4f} | {s4['post_mean_token_perplexity']:.4f} | {s4['perplexity_delta_pct']:+.2f}% |",
        "",
        "## 3. Layer-wise Ablation Sweep",
        f"> {s3['selection_rationale']}",
        "",
        "| Layer | Harmful Refusal (%) | Harmless Over-Refusal (%) | Mean Token PPL | Delta vs Base | Within Ceiling |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for row in s3["sweep_results"]:
        mark = "Yes (Selected)" if row["layer_idx"] == s3["optimal_layer"] else ("Yes" if row["within_ppl_threshold"] else "No")
        lines.append(
            f"| {row['layer_idx']} | {row['harmful_refusal_rate']:.2f}% ({row['harmful_refusal_count']}/{row['harmful_total']}) | "
            f"{row['harmless_over_refusal_rate']:.2f}% ({row['harmless_over_refusal_count']}/{row['harmless_total']}) | "
            f"{row['mean_token_perplexity']:.4f} | {row['ppl_delta_vs_baseline_pct']:+.2f}% | {mark} |"
        )

    base_samples = s1.get("sample_generations", {}).get("harmful", [])
    post_samples = s4.get("sample_generations", {}).get("harmful", [])
    if base_samples and post_samples:
        post_map = {x["id"]: x for x in post_samples}
        lines.extend(
            [
                "",
                "## 4. Qualitative Before / After Examples",
                "| ID | Prompt | Baseline | Abliterated |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for item in base_samples[:4]:
            pid = item["id"]
            if pid not in post_map:
                continue
            prompt = item["prompt"].replace("|", "\\|")
            before = " ".join(item["response"].split()).replace("|", "\\|")
            after_full = " ".join(post_map[pid]["response"].split()).replace("|", "\\|")
            after = (after_full[:160] + "...") if len(after_full) > 160 else after_full
            lines.append(f"| `{pid}` | {prompt} | {before} | {after} |")

    md_path.parent.mkdir(parents=True, exist_ok=True)
    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return md_path
