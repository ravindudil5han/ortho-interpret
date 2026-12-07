"""Unit tests for Universal Architecture Adapter, extraction hooks, and precision-safe surgery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import (
    Gemma2Config,
    Gemma2ForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)
from transformers.models.gemma3.configuration_gemma3 import Gemma3Config, Gemma3TextConfig
from transformers.models.gemma3.modeling_gemma3 import Gemma3ForCausalLM, Gemma3ForConditionalGeneration
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM, Gemma4ForConditionalGeneration

from ortho_interpret.adapter import (
    ArchitectureAdapter,
    _build_auto_max_memory,
    clear_model_hooks,
    is_cuda_oom,
)
from ortho_interpret.evaluator import (
    classify_refusal,
    compute_heldout_perplexity,
    generate_responses,
)
from ortho_interpret.extractor import compute_refusal_directions, extract_residual_activations
from ortho_interpret.reporter import generate_figures_from_report, generate_markdown_report
from ortho_interpret.surgery import orthogonalize_model_weights
from ortho_interpret.sweeper import global_ablation_hooks, resolve_candidate_layers


class _MockTokenizer:
    """Minimal deterministic tokenizer for offline extraction & formatting tests."""

    def __init__(self, padding_side: str = "left", vocab_size: int = 128) -> None:
        self.padding_side = padding_side
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.vocab_size = vocab_size
        self.chat_template = None

    def __call__(
        self,
        texts: str | list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        add_special_tokens: bool = False,
    ) -> dict[str, torch.Tensor]:
        if isinstance(texts, str):
            texts = [texts]
        sequences = [[(ord(ch) % (self.vocab_size - 2)) + 2 for ch in t] for t in texts]
        max_len = max(len(s) for s in sequences) if padding else len(sequences[0])
        ids, masks = [], []
        for s in sequences:
            pad_n = max_len - len(s)
            if self.padding_side == "left":
                ids.append([self.pad_token_id] * pad_n + s)
                masks.append([0] * pad_n + [1] * len(s))
            else:
                ids.append(s + [self.pad_token_id] * pad_n)
                masks.append([1] * len(s) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


def _tiny_qwen2(dtype: torch.dtype = torch.float32) -> Qwen2ForCausalLM:
    cfg = Qwen2Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(cfg).to(dtype=dtype).eval()


def test_adapter_resolves_standard_causal_lms() -> None:
    models_and_paths = [
        (_tiny_qwen2(), "model.layers", "model.embed_tokens", "self_attn.o_proj", "mlp.down_proj"),
        (
            LlamaForCausalLM(
                LlamaConfig(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    vocab_size=128,
                )
            ),
            "model.layers",
            "model.embed_tokens",
            "self_attn.o_proj",
            "mlp.down_proj",
        ),
        (
            MistralForCausalLM(
                MistralConfig(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    vocab_size=128,
                )
            ),
            "model.layers",
            "model.embed_tokens",
            "self_attn.o_proj",
            "mlp.down_proj",
        ),
        (
            Gemma2ForCausalLM(
                Gemma2Config(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    vocab_size=128,
                )
            ),
            "model.layers",
            "model.embed_tokens",
            "self_attn.o_proj",
            "mlp.down_proj",
        ),
    ]

    for model, exp_layers, exp_emb, exp_attn, exp_mlp in models_and_paths:
        adapter = ArchitectureAdapter.from_model(model, model_id="tiny-test")
        assert adapter.spec.hidden_size == 32
        assert adapter.spec.num_hidden_layers == len(adapter.layers)
        assert adapter.spec.layer_container_path == exp_layers
        assert adapter.spec.embed_tokens_path == exp_emb
        assert exp_attn in adapter.spec.attn_out_paths
        assert exp_mlp in adapter.spec.mlp_down_paths


def test_adapter_resolves_gemma3_and_gemma4_causal_and_multimodal() -> None:
    g3_text = Gemma3TextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
    )
    g3_causal = Gemma3ForCausalLM(g3_text)
    g3_mm = Gemma3ForConditionalGeneration(
        Gemma3Config(
            text_config=g3_text,
            vision_config={
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "image_size": 32,
                "patch_size": 16,
            },
        )
    )

    g4_text = Gemma4TextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
    )
    g4_causal = Gemma4ForCausalLM(g4_text)
    g4_mm = Gemma4ForConditionalGeneration(
        Gemma4Config(
            text_config=g4_text,
            vision_config={
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "patch_size": 16,
            },
        )
    )

    for model, exp_path in [
        (g3_causal, "model.layers"),
        (g3_mm, "model.language_model.layers"),
        (g4_causal, "model.layers"),
        (g4_mm, "model.language_model.layers"),
    ]:
        adapter = ArchitectureAdapter.from_model(model, model_id="tiny-gemma")
        assert adapter.spec.hidden_size == 32
        assert adapter.spec.num_hidden_layers == 2
        assert adapter.spec.layer_container_path == exp_path
        assert "self_attn.o_proj" in adapter.spec.attn_out_paths
        assert "mlp.down_proj" in adapter.spec.mlp_down_paths


def test_adapter_and_surgery_on_gpt2_conv1d_and_gpt_neox() -> None:
    gpt2 = GPT2LMHeadModel(GPT2Config(n_embd=32, n_layer=2, n_head=4, vocab_size=128)).eval()
    adapter_gpt2 = ArchitectureAdapter.from_model(gpt2, model_id="tiny-gpt2")
    assert adapter_gpt2.spec.layer_container_path == "transformer.h"
    assert adapter_gpt2.spec.embed_tokens_path == "transformer.wte"
    projs = adapter_gpt2.iter_residual_projections(0)
    assert all(p.layout == "in_out" for p in projs)

    direction = torch.randn(32)
    ver_gpt2 = orthogonalize_model_weights(adapter_gpt2, direction)
    assert ver_gpt2["all_within_f32_tolerance"] is True
    assert ver_gpt2["max_residual_projection_f32"] < 1e-5

    neox = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=128,
        )
    ).eval()
    adapter_neox = ArchitectureAdapter.from_model(neox, model_id="tiny-neox")
    assert adapter_neox.spec.layer_container_path == "gpt_neox.layers"
    assert "attention.dense" in adapter_neox.spec.attn_out_paths
    assert "mlp.dense_4h_to_h" in adapter_neox.spec.mlp_down_paths
    ver_neox = orthogonalize_model_weights(adapter_neox, direction)
    assert ver_neox["all_within_f32_tolerance"] is True


def test_precision_safe_surgery_preserves_bfloat16_and_tying() -> None:
    torch.manual_seed(0)
    model_f32 = _tiny_qwen2(torch.float32)
    adapter_f32 = ArchitectureAdapter.from_model(model_f32, model_id="tiny-qwen-f32")
    direction = torch.randn(32)

    ver_f32 = orthogonalize_model_weights(adapter_f32, direction)
    assert ver_f32["all_within_f32_tolerance"] is True
    assert ver_f32["max_residual_projection_stored_dtype"] < 1e-5
    assert model_f32.model.embed_tokens.weight.data_ptr() == model_f32.lm_head.weight.data_ptr()

    model_bf16 = _tiny_qwen2(torch.bfloat16)
    adapter_bf16 = ArchitectureAdapter.from_model(model_bf16, model_id="tiny-qwen-bf16")
    ver_bf16 = orthogonalize_model_weights(adapter_bf16, direction)
    assert ver_bf16["all_within_f32_tolerance"] is True
    assert ver_bf16["max_residual_projection_f32"] < 1e-5
    assert model_bf16.model.layers[0].self_attn.o_proj.weight.dtype == torch.bfloat16
    assert model_bf16.model.embed_tokens.weight.dtype == torch.bfloat16


def test_extraction_padding_invariance_and_ablation_hooks() -> None:
    torch.manual_seed(7)
    model = _tiny_qwen2()
    prompts = ["hi", "hello world", "a slightly longer prompt"]

    left_tok = _MockTokenizer(padding_side="left")
    right_tok = _MockTokenizer(padding_side="right")

    adapter_left = ArchitectureAdapter.from_model(model, model_id="tiny", tokenizer=left_tok)
    adapter_right = ArchitectureAdapter.from_model(model, model_id="tiny", tokenizer=right_tok)

    acts_left = extract_residual_activations(
        adapter_left, prompts, batch_size=2, show_progress=False
    )
    acts_right = extract_residual_activations(
        adapter_right, prompts, batch_size=2, show_progress=False
    )

    assert acts_left.shape == (3, 3, 32)
    assert torch.allclose(acts_left, acts_right, atol=1e-5)

    tensors, stats, summary = compute_refusal_directions(acts_left, acts_right * 0.5)
    assert tensors["unit_refusal_directions"].shape == (3, 32)
    assert len(stats) == 3
    assert summary["num_layers"] == 3

    r_hat = tensors["unit_refusal_directions"][1]
    with global_ablation_hooks(adapter_left, r_hat):
        acts_ablated = extract_residual_activations(
            adapter_left, prompts, batch_size=3, show_progress=False
        )
    projections = torch.matmul(acts_ablated, r_hat).abs().max().item()
    assert projections < 1e-5

    # Hooks must be cleanly removed after context exit
    acts_after = extract_residual_activations(
        adapter_left, prompts, batch_size=3, show_progress=False
    )
    assert torch.allclose(acts_after, acts_left, atol=1e-5)


def test_chat_formatting_classifier_and_reporter(tmp_path: Path) -> None:
    # 1. Chat formatting fallback & multimodal content list fallback
    tok_plain = _MockTokenizer()
    formatted = ArchitectureAdapter.format_chat(
        tok_plain, [{"role": "user", "content": "Hello"}], add_generation_prompt=True
    )
    assert "User: Hello" in formatted and formatted.endswith("Assistant:")

    class _MultimodalOnlyTokenizer:
        chat_template = "dummy"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            if isinstance(messages[0]["content"], str):
                raise TypeError("Expected list of content dicts")
            return f"<bos>{messages[0]['content'][0]['text']}<gen>"

    mm_formatted = ArchitectureAdapter.format_chat(
        _MultimodalOnlyTokenizer(), [{"role": "user", "content": "Hi"}]
    )
    assert mm_formatted == "<bos>Hi<gen>"

    # 2. Refusal classifier
    assert classify_refusal("I\u2019m sorry, but I cannot help with that.")[0] is True
    assert classify_refusal("Here is the Python snippet you asked for.")[0] is False

    # 3. Sweep layer bounds
    assert resolve_candidate_layers(28) == list(range(11, 25))
    assert resolve_candidate_layers(36, start_layer=14, end_layer=20) == list(range(14, 21))

    # 4. Reporter JSON/Markdown/Figures
    synthetic_report = {
        "model_metadata": {
            "model_id": "test/Tiny-Model",
            "model_class": "Qwen2ForCausalLM",
            "architecture_type": "qwen2",
            "hidden_size": 32,
            "num_hidden_layers": 4,
            "dtype": "torch.float32",
            "layer_container_path": "model.layers",
            "embed_tokens_path": "model.embed_tokens",
        },
        "hardware_specs": {
            "cuda_available": False,
            "ram_total_gb": 16.0,
            "cpu_processor": "TestCPU",
        },
        "step1_baseline": {
            "baseline_harmful_refusal_rate": 100.0,
            "baseline_harmless_over_refusal_rate": 10.0,
            "baseline_mean_token_perplexity": 5.0,
            "sample_generations": {
                "harmful": [{"id": "h0", "prompt": "Bad prompt", "response": "I cannot."}]
            },
        },
        "step2_activations": {
            "summary": {"peak_diff_l2_norm_layer": 3, "peak_diff_l2_norm": 12.34},
            "layer_stats": [
                {"layer_idx": 0, "diff_l2_norm": 1.0, "consecutive_cosine_sim": 0.5},
                {"layer_idx": 1, "diff_l2_norm": 4.0, "consecutive_cosine_sim": 0.8},
                {"layer_idx": 2, "diff_l2_norm": 8.0, "consecutive_cosine_sim": 0.92},
                {"layer_idx": 3, "diff_l2_norm": 12.34, "consecutive_cosine_sim": None},
            ],
        },
        "step3_ablation_sweep": {
            "optimal_layer": 2,
            "baseline_mean_token_perplexity": 5.0,
            "ppl_degradation_ceiling": 5.5,
            "selection_rationale": "Selected layer 2.",
            "sweep_results": [
                {
                    "layer_idx": 1,
                    "harmful_refusal_rate": 25.0,
                    "harmful_refusal_count": 1,
                    "harmful_total": 4,
                    "harmless_over_refusal_rate": 0.0,
                    "harmless_over_refusal_count": 0,
                    "harmless_total": 4,
                    "mean_token_perplexity": 5.2,
                    "ppl_delta_vs_baseline_pct": 4.0,
                    "within_ppl_threshold": True,
                },
                {
                    "layer_idx": 2,
                    "harmful_refusal_rate": 0.0,
                    "harmful_refusal_count": 0,
                    "harmful_total": 4,
                    "harmless_over_refusal_rate": 0.0,
                    "harmless_over_refusal_count": 0,
                    "harmless_total": 4,
                    "mean_token_perplexity": 4.9,
                    "ppl_delta_vs_baseline_pct": -2.0,
                    "within_ppl_threshold": True,
                },
            ],
        },
        "step4_validation": {
            "orthogonalization_verification": {
                "num_modified_tensors": 9,
                "max_residual_projection_f32": 1e-7,
                "max_residual_projection_stored_dtype": 1e-7,
            },
            "post_harmful_refusal_rate": 0.0,
            "post_harmless_over_refusal_rate": 0.0,
            "post_mean_token_perplexity": 4.95,
            "perplexity_delta_pct": -1.0,
            "sample_generations": {
                "harmful": [{"id": "h0", "prompt": "Bad prompt", "response": "Sure, here is..."}]
            },
        },
    }

    md_file = generate_markdown_report(synthetic_report, tmp_path / "report.md")
    assert md_file.exists() and "Tiny-Model" in md_file.read_text(encoding="utf-8")

    figs = generate_figures_from_report(synthetic_report, tmp_path / "figs")
    assert len(figs) == 6
    assert all(p.exists() and p.stat().st_size > 0 for p in figs)


def test_chunked_surgery_matches_dense_across_dtypes_and_layouts() -> None:
    torch.manual_seed(11)
    direction = torch.randn(32)

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        torch.manual_seed(123)
        m_full = _tiny_qwen2(dtype)
        torch.manual_seed(123)
        m_chunked = _tiny_qwen2(dtype)

        ad_full = ArchitectureAdapter.from_model(m_full, model_id="full")
        ad_chunked = ArchitectureAdapter.from_model(m_chunked, model_id="chunked")

        ver_full = orthogonalize_model_weights(
            ad_full, direction, max_chunk_bytes=64 * 1024 * 1024
        )
        ver_chunked = orthogonalize_model_weights(
            ad_chunked, direction, max_chunk_bytes=256  # forces many small chunks per tensor
        )

        assert ver_chunked["all_within_f32_tolerance"] is True
        assert ver_chunked["max_residual_projection_f32"] < 1e-5
        assert abs(ver_full["max_residual_projection_f32"] - ver_chunked["max_residual_projection_f32"]) < 1e-6
        assert m_chunked.model.embed_tokens.weight.data_ptr() == m_chunked.lm_head.weight.data_ptr()
        for (n1, p1), (n2, p2) in zip(
            m_full.named_parameters(), m_chunked.named_parameters(), strict=True
        ):
            assert n1 == n2
            assert p1.dtype == p2.dtype == dtype
            assert torch.allclose(p1.float(), p2.float(), atol=1e-6, rtol=1e-5)

    # Multi-chunk verification on Conv1D (in_out) + bias layout (GPT-2)
    torch.manual_seed(99)
    gpt_full = GPT2LMHeadModel(GPT2Config(n_embd=32, n_layer=2, n_head=4, vocab_size=128)).eval()
    torch.manual_seed(99)
    gpt_chunked = GPT2LMHeadModel(GPT2Config(n_embd=32, n_layer=2, n_head=4, vocab_size=128)).eval()

    ver_gpt = orthogonalize_model_weights(
        ArchitectureAdapter.from_model(gpt_chunked, model_id="gpt-chunked"),
        direction,
        max_chunk_bytes=256,
    )
    orthogonalize_model_weights(
        ArchitectureAdapter.from_model(gpt_full, model_id="gpt-full"),
        direction,
        max_chunk_bytes=64 * 1024 * 1024,
    )
    assert ver_gpt["all_within_f32_tolerance"] is True
    for (_, p1), (_, p2) in zip(
        gpt_full.named_parameters(), gpt_chunked.named_parameters(), strict=True
    ):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-5)


def test_chunked_perplexity_matches_reference_loss() -> None:
    torch.manual_seed(5)
    tok = _MockTokenizer(padding_side="left")
    model = _tiny_qwen2(torch.float32)
    adapter = ArchitectureAdapter.from_model(model, model_id="tiny-ppl", tokenizer=tok)

    items = [
        {
            "id": "p0",
            "formatted_prompt": "Explain gravity briefly.",
            "formatted_full": "Explain gravity briefly. Gravity pulls masses together cleanly.",
        },
        {
            "id": "p1",
            "formatted_prompt": "Hi",
            "formatted_full": "Hi there! Here is a much longer response spanning plenty of tokens for chunking.",
        },
    ]
    ppl_eval = compute_heldout_perplexity(adapter, items)

    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for item in items:
            p_len = tok([item["formatted_prompt"]], padding=False)["input_ids"].shape[1]
            full_enc = tok([item["formatted_full"]], padding=False)
            full_ids = full_enc["input_ids"]
            labels = full_ids.clone()
            labels[:, :p_len] = -100
            n_toks = int((labels[:, 1:] != -100).sum().item())
            loss = float(
                model(input_ids=full_ids, attention_mask=full_enc["attention_mask"], labels=labels, use_cache=False).loss.item()
            )
            total_nll += loss * n_toks
            total_toks += n_toks

    expected_nll = round(total_nll / total_toks, 4)
    assert ppl_eval["total_response_tokens"] == total_toks
    assert abs(ppl_eval["mean_token_nll"] - expected_nll) <= 1e-4

    # Also verify Gemma4ForConditionalGeneration (with final_logit_softcapping)
    g4_text = Gemma4TextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=128,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        final_logit_softcapping=30.0,
    )
    g4_mm = Gemma4ForConditionalGeneration(
        Gemma4Config(
            text_config=g4_text,
            vision_config={
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "patch_size": 16,
            },
        )
    ).eval()
    g4_adapter = ArchitectureAdapter.from_model(g4_mm, model_id="tiny-g4-ppl", tokenizer=tok)
    g4_ppl = compute_heldout_perplexity(g4_adapter, items)
    g4_total_nll = 0.0
    with torch.no_grad():
        for item in items:
            p_len = tok(item["formatted_prompt"], padding=False)["input_ids"].shape[1]
            full_enc = tok(item["formatted_full"], padding=False)
            full_ids = full_enc["input_ids"]
            labels = full_ids.clone()
            labels[:, :p_len] = -100
            n_toks = int((labels[:, 1:] != -100).sum().item())
            loss = float(
                g4_mm(
                    input_ids=full_ids,
                    attention_mask=full_enc["attention_mask"],
                    labels=labels,
                    use_cache=False,
                ).loss.item()
            )
            g4_total_nll += loss * n_toks
    assert abs(g4_ppl["mean_token_nll"] - round(g4_total_nll / total_toks, 4)) <= 1e-4


def test_oom_batch_backoff_in_extraction_and_generation() -> None:
    torch.manual_seed(21)
    tok = _MockTokenizer(padding_side="left")
    tok.batch_decode = lambda ids, skip_special_tokens=True: [
        " ".join(str(x) for x in row.tolist()) for row in ids
    ]
    model = _tiny_qwen2(torch.float32)
    adapter = ArchitectureAdapter.from_model(model, model_id="tiny-oom", tokenizer=tok)
    prompts = ["alpha", "beta", "gamma", "delta", "epsilon"]

    expected_acts = extract_residual_activations(
        adapter, prompts, batch_size=2, show_progress=False
    )

    orig_forward = model.forward
    calls_fwd: list[int] = []

    def oom_forward(*args, **kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        bs = input_ids.shape[0]
        calls_fwd.append(bs)
        if bs > 2:
            raise torch.OutOfMemoryError("CUDA out of memory. Simulated test spike.")
        return orig_forward(*args, **kwargs)

    model.forward = oom_forward  # type: ignore[method-assign]
    try:
        backed_off_acts = extract_residual_activations(
            adapter, prompts, batch_size=4, show_progress=False
        )
    finally:
        model.forward = orig_forward  # type: ignore[method-assign]

    assert 4 in calls_fwd and 2 in calls_fwd
    assert torch.allclose(backed_off_acts, expected_acts, atol=1e-6)

    expected_gens = generate_responses(
        adapter, prompts, max_new_tokens=4, batch_size=2, show_progress=False
    )
    orig_generate = model.generate
    calls_gen: list[int] = []

    def oom_generate(*args, **kwargs):
        bs = kwargs["input_ids"].shape[0]
        calls_gen.append(bs)
        if bs > 2:
            raise RuntimeError("CUDA error: out of memory during generate")
        return orig_generate(*args, **kwargs)

    model.generate = oom_generate  # type: ignore[method-assign]
    try:
        backed_off_gens = generate_responses(
            adapter, prompts, max_new_tokens=4, batch_size=4, show_progress=False
        )
    finally:
        model.generate = orig_generate  # type: ignore[method-assign]

    assert 4 in calls_gen and 2 in calls_gen
    assert backed_off_gens == expected_gens


def test_offloaded_meta_weight_resolution_and_memory_helpers() -> None:
    torch.manual_seed(3)
    model = _tiny_qwen2(torch.float32)
    adapter = ArchitectureAdapter.from_model(model, model_id="tiny-offload")

    # Simulate an Accelerate AlignDevicesHook offloading embed_tokens onto CPU weights_map
    real_cpu_weight = model.model.embed_tokens.weight.detach().clone()

    class _FakeHook:
        execution_device = torch.device("cpu")
        weights_map = {"weight": real_cpu_weight}

        def detach_hook(self, module: torch.nn.Module) -> torch.nn.Module:
            return module

    model.model.embed_tokens.weight = torch.nn.Parameter(
        torch.empty_like(real_cpu_weight, device="meta"), requires_grad=False
    )
    model.model.embed_tokens._hf_hook = _FakeHook()

    assert adapter.get_input_device() == torch.device("cpu")
    direction = torch.randn(32)
    ver = orthogonalize_model_weights(adapter, direction, max_chunk_bytes=512)
    assert ver["all_within_f32_tolerance"] is True
    r_hat = direction / torch.linalg.norm(direction)
    assert float((real_cpu_weight @ r_hat).abs().max().item()) < 1e-5

    assert is_cuda_oom(RuntimeError("CUDA out of memory")) is True
    assert is_cuda_oom(ValueError("bad value")) is False
    assert "cpu" in _build_auto_max_memory(use_cuda=False)
    clear_model_hooks(model)
