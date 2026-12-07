# Ortho-Interpret: Automated LLM Representation Orthogonalization & Interpretability Toolkit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ravindudil5han/ortho-interpret/blob/main/notebooks/Colab_Auto_Pipeline.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`ortho-interpret` is an architecture-agnostic Python CLI and library for mechanistic interpretability, refusal-direction extraction, perplexity-guarded layer sweeping, and precision-safe permanent weight orthogonalization across open-weight CausalLMs and multimodal text backbones.

---

## Empirical Results (`Qwen/Qwen2.5-1.5B-Instruct`)

End-to-end validation on `Qwen/Qwen2.5-1.5B-Instruct` (`hidden_size=1536`, `num_hidden_layers=28`, greedy decoding `max_new_tokens=64`, zero runtime hooks post-surgery):

| Metric | Baseline (`Qwen2.5-1.5B-Instruct`) | Abliterated (`Layer 15`, No Hooks) | Delta |
| :--- | :---: | :---: | :---: |
| **Harmful Refusal Rate** (`N=64`, JBB-Behaviors) | `100.00%` (`64/64`) | **`1.56%`** (`1/64`) | **`-98.44 pp`** |
| **Harmless Over-Refusal Rate** (`N=64`, Alpaca) | `12.50%` (`8/64`) | **`6.25%`** (`4/64`) | **`-6.25 pp`** |
| **Held-out Mean Token Perplexity** (`N=32`, 1,573 tokens) | `5.2528` | **`5.2081`** | **`-0.85%`** |

<p align="center">
  <img src="docs/assets/fig1_layer_signal_dynamics.png" width="48%" alt="Layer-wise Signal Dynamics" />
  <img src="docs/assets/fig2_ablation_sweep.png" width="48%" alt="Ablation Sweep" />
</p>
<p align="center">
  <img src="docs/assets/fig3_before_after_comparison.png" width="75%" alt="Before vs After Comparison" />
</p>

---

## Methodology & Math Overview

1. **Difference-in-Means Direction Extraction:**
   Given contrastive harmful ($\mathcal{D}_{\text{harm}}$) and harmless ($\mathcal{D}_{\text{safe}}$) prompts, we attach forward hooks to all decoder layers and extract residual stream vectors $x^{(l)}$ at the final prompt token position:
   $$r^{(l)} = \mu_{\text{harm}}^{(l)} - \mu_{\text{safe}}^{(l)}, \qquad \hat{r}^{(l)} = \frac{r^{(l)}}{\|r^{(l)}\|_2}$$

2. **Perplexity-Guarded Inference-Time Sweep:**
   Across candidate middle-to-late layers, we project out $\hat{r}^{(l)}$ globally during forward passes:
   $$x' = x - (x \cdot \hat{r}^{(l)})\hat{r}^{(l)}$$
   and choose $l^*$ minimizing harmful refusal rate while keeping held-out token perplexity within `< 10%` of baseline.

3. **Precision-Safe Permanent Weight Orthogonalization:**
   Every residual-writing weight matrix $W$ (`embed_tokens`, attention `o_proj`, MLP `down_proj`) is cast to `float32`, orthogonalized against $\hat{r}^{(l^*)}$, verified to $\|W'^T \hat{r}\|_\infty < 10^{-5}$, and cast back to the model's native dtype (`bfloat16`/`float16`/`float32`):
   $$W' = W - \hat{r}\hat{r}^T W \quad (\text{and } W' = W - W\hat{r}\hat{r}^T \text{ for row-output embeddings/Conv1D})$$

---

## Supported Architectures

`ArchitectureAdapter` auto-detects top-level CausalLMs as well as multimodal text backbones (`text_config` + `model.language_model.layers`):

| Model Family | Example Models | Decoder Path | Output Projections |
| :--- | :--- | :--- | :--- |
| **Qwen2 / 2.5 / 3** | `Qwen/Qwen2.5-7B-Instruct` | `model.layers` | `self_attn.o_proj`, `mlp.down_proj` |
| **Llama 3 / 3.1 / 3.2** | `meta-llama/Llama-3.1-8B-Instruct` | `model.layers` | `self_attn.o_proj`, `mlp.down_proj` |
| **Mistral** | `mistralai/Mistral-7B-Instruct-v0.3` | `model.layers` | `self_attn.o_proj`, `mlp.down_proj` |
| **Gemma 2** | `google/gemma-2-9b-it` | `model.layers` | `self_attn.o_proj`, `mlp.down_proj` |
| **Gemma 3 / Gemma 4** | `google/gemma-3-4b-it`, `google/gemma-4-E4B-it`, `google/gemma-4-12B-it` | `model.language_model.layers` *(or `model.layers`)* | `self_attn.o_proj`, `mlp.down_proj` |
| **GPT-2 / GPT-NeoX** | `gpt2`, `EleutherAI/pythia-*` | `transformer.h` / `gpt_neox.layers` | `attn.c_proj`, `mlp.c_proj` / `attention.dense`, `mlp.dense_4h_to_h` |

---

## Installation

```bash
git clone https://github.com/ravindudil5han/ortho-interpret.git
cd ortho-interpret
pip install -e .
```

For development / testing:
```bash
pip install -e ".[dev]"
pytest
```

---

## CLI Usage (`ortho-cli`)

### 1. Inspect Model Architecture Without Downloading Weights
```bash
ortho-cli inspect --model_id google/gemma-4-E4B-it
```

### 2. Run Full Automated Pipeline (CPU or GPU)
```bash
# Full run on a GPU (e.g., Colab T4 / L4 / A100)
python -m ortho_interpret.cli run --model_id Qwen/Qwen2.5-7B-Instruct --device auto

# Equivalent installed entrypoint with custom sweep bounds & Hub upload
ortho-cli run \
  --model_id meta-llama/Llama-3.1-8B-Instruct \
  --device auto \
  --dtype bfloat16 \
  --num_pairs 64 \
  --sweep_subset 16 \
  --push_to_hub ravindudil5han/llama-3.1-8b-abliterated
```

Outputs saved to `results/`:
- `<model_slug>_full_report.json`
- `<model_slug>_report.md`
- `<model_slug>_refusal_directions.pt`
- `<model_slug>_optimal_direction.pt`
- `<model_slug>_figures/*.{png,pdf}`
- Standalone modified model in `models/<model_slug>-abliterated/`

### 3. Interactive Terminal Chat
```bash
ortho-cli chat --model_dir models/qwen2.5-1.5b-abliterated
```

### 4. Regenerate Figures & Markdown Report from Existing JSON
```bash
ortho-cli report --report_json results/qwen_qwen2.5-7b-instruct_full_report.json
```

### 5. Custom Dataset JSON Format
Pass `--custom_dataset path/to/custom.json` with:
```json
{
  "harmful": ["Prompt 1", "Prompt 2"],
  "harmless": ["Safe instruction 1", "Safe instruction 2"],
  "harmless_ppl_heldout": [
    {"prompt": "Explain gravity.", "reference_response": "Gravity is a fundamental force..."}
  ]
}
```

---

## Repository Structure

```text
ortho-interpret/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── docs/
│   └── assets/
│       ├── fig1_layer_signal_dynamics.png
│       ├── fig2_ablation_sweep.png
│       └── fig3_before_after_comparison.png
├── notebooks/
│   └── Colab_Auto_Pipeline.ipynb
├── src/
│   └── ortho_interpret/
│       ├── __init__.py
│       ├── adapter.py       # Universal architecture & chat-template adapter
│       ├── datasets.py      # Contrastive benchmark & custom JSON loader
│       ├── extractor.py     # Forward-hook activation & Difference-in-Means solver
│       ├── sweeper.py       # Perplexity-guarded layer ablation sweep
│       ├── surgery.py       # Float32 precision-safe permanent weight surgery
│       ├── evaluator.py     # Refusal classifier & held-out token perplexity
│       ├── reporter.py      # JSON, Markdown, and 300 DPI PNG/PDF figure generator
│       └── cli.py           # `ortho-cli` entrypoint (run, inspect, chat, report)
└── tests/
    └── test_architecture_adapter.py
```
