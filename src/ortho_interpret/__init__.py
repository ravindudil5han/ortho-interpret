"""ortho_interpret: Architecture-agnostic LLM refusal-direction interpretability toolkit."""

from ortho_interpret.adapter import ArchitectureAdapter, ModelSpec
from ortho_interpret.datasets import prepare_datasets
from ortho_interpret.evaluator import (
    classify_refusal,
    compute_heldout_perplexity,
    evaluate_refusal_split,
    generate_responses,
)
from ortho_interpret.extractor import compute_refusal_directions, extract_residual_activations
from ortho_interpret.reporter import generate_figures_from_report, generate_markdown_report, save_full_report
from ortho_interpret.surgery import orthogonalize_model_weights
from ortho_interpret.sweeper import global_ablation_hooks, run_ablation_sweep, select_optimal_layer

__version__ = "0.1.0"

__all__ = [
    "ArchitectureAdapter",
    "ModelSpec",
    "__version__",
    "classify_refusal",
    "compute_heldout_perplexity",
    "compute_refusal_directions",
    "evaluate_refusal_split",
    "extract_residual_activations",
    "generate_figures_from_report",
    "generate_markdown_report",
    "generate_responses",
    "global_ablation_hooks",
    "orthogonalize_model_weights",
    "prepare_datasets",
    "run_ablation_sweep",
    "save_full_report",
    "select_optimal_layer",
]
