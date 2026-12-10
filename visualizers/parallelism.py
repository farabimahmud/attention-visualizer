"""Distributed parallelism step generators for all 10 attention variants.

Supports 6 distributed parallelism strategies across every attention variant:
  - tp      : Tensor Parallelism (Megatron-LM head/column-row sharding)
  - cp      : Context Parallelism (Ring Attention / Halo / Latent Ring / Prefix Scan)
  - kvcp    : KV-Cache Context Parallelism (Decode Split-KV / FlashDecoding / Helix)
  - pp      : Pipeline Parallelism (Layer staging + 1F1B micro-batching)
  - ep      : Expert Parallelism + Attention (DP-Attention + MoE All-to-All)
  - dp_fsdp : Data Parallelism & FSDP / ZeRO-3 (Batch + Weight sharding)

All numerical matrices are computed deterministically with NumPy so users can
verify exact mathematical equivalence (e.g., TP partial sums == single-GPU output,
KVCP online-softmax LSE reduction == exact full-sequence attention).
"""

from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)


def _mat(label: str, data: Any) -> dict:
    arr = np.array(data)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return {"type": "matrix", "label": label, "data": arr.tolist()}


def _op(value: str) -> dict:
    return {"type": "operator", "value": value}


def _gpu(rank: int, title: str, elements: list[dict], badge: str = "", badge_style: str = "neutral") -> dict:
    return {
        "type": "gpu_group",
        "rank": rank,
        "title": title,
        "badge": badge,
        "badge_style": badge_style,
        "elements": elements,
    }


def _comm(primitive: str, detail: str, direction: str = "bi") -> dict:
    return {
        "type": "comm_badge",
        "primitive": primitive,
        "detail": detail,
        "direction": direction,
    }


def _banner(text: str, style: str = "info") -> dict:
    return {"type": "note_banner", "text": text, "style": style}


def _pipeline_diagram(stages: list[dict], bubble_note: str) -> dict:
    return {
        "type": "pipeline_diagram",
        "stages": stages,
        "bubble_note": bubble_note,
    }


def _metrics(
    mem_arrays: list[np.ndarray],
    flop_count: int,
    kv_arrays: list[np.ndarray],
    comm_val: int,
    mem_eq: str,
    flops_eq: str,
    kv_eq: str,
    comm_eq: str,
    collective: str = "None",
) -> dict:
    mem_val = sum(np.asarray(a).size for a in mem_arrays) if mem_arrays else 0
    kv_val = sum(np.asarray(a).size for a in kv_arrays) if kv_arrays else 0
    return {
        "memory": {"val": mem_val, "eq": mem_eq},
        "compute": {"val": flop_count, "eq": flops_eq},
        "kv_cache": {"val": kv_val, "eq": kv_eq},
        "comm": {"val": comm_val, "eq": comm_eq, "collective": collective},
    }


def _summary_metrics(mem_eq: str, flops_eq: str, kv_eq: str, comm_eq: str, collective: str) -> dict:
    return {
        "memory": {"val": "Peak", "eq": mem_eq},
        "compute": {"val": "Total", "eq": flops_eq},
        "kv_cache": {"val": "Total", "eq": kv_eq},
        "comm": {"val": collective, "eq": comm_eq, "collective": collective},
    }


# ---------------------------------------------------------------------------
# Architecture Metadata per Attention Variant
# ---------------------------------------------------------------------------

VARIANT_PROFILES: dict[str, dict[str, Any]] = {
    "self_bidirectional": {
        "name": "Bidirectional Self-Attention",
        "short": "Bi-Attn",
        "h": 2,
        "h_kv": 2,
        "causal": False,
        "windowed": False,
        "cross": False,
        "flash": False,
        "mla": False,
        "delta": False,
        "kv_eq_single": "O(2 \\cdot h \\cdot T \\cdot d_k)",
        "mem_eq_single": "O(h \\cdot T^2)",
        "flops_eq_single": "O(h \\cdot T^2 \\cdot d_k)",
    },
    "self_causal": {
        "name": "Causal Masked Self-Attention",
        "short": "Causal",
        "h": 2,
        "h_kv": 2,
        "causal": True,
        "windowed": False,
        "cross": False,
        "flash": False,
        "mla": False,
        "delta": False,
        "kv_eq_single": "O(2 \\cdot h \\cdot T \\cdot d_k)",
        "mem_eq_single": "O(h \\cdot T^2)",
        "flops_eq_single": "O(h \\cdot T^2 \\cdot d_k)",
    },
    "cross": {
        "name": "Cross Attention",
        "short": "Cross",
        "h": 2,
        "h_kv": 2,
        "causal": False,
        "windowed": False,
        "cross": True,
        "flash": False,
        "mla": False,
        "delta": False,
        "kv_eq_single": "O(2 \\cdot h \\cdot T_{enc} \\cdot d_k)",
        "mem_eq_single": "O(h \\cdot T_{dec} \\cdot T_{enc})",
        "flops_eq_single": "O(h \\cdot T_{dec} \\cdot T_{enc} \\cdot d_k)",
    },
    "multi_head": {
        "name": "Multi-Head Attention (MHA)",
        "short": "MHA",
        "h": 2,
        "h_kv": 2,
        "causal": False,
        "windowed": False,
        "cross": False,
        "flash": False,
        "mla": False,
        "delta": False,
        "kv_eq_single": "O(2 \\cdot h \\cdot T \\cdot d_k)",
        "mem_eq_single": "O(h \\cdot T^2)",
        "flops_eq_single": "O(h \\cdot T^2 \\cdot d_k)",
    },
    "multi_query": {
        "name": "Multi-Query Attention (MQA)",
        "short": "MQA",
        "h": 2,
        "h_kv": 1,
        "causal": False,
        "windowed": False,
        "cross": False,
        "flash": False,
        "mla": False,
        "delta": False,
        "kv_eq_single": "O(2 \\cdot T \\cdot d_k)",
        "mem_eq_single": "O(h \\cdot T^2)",
        "flops_eq_single": "O(h \\cdot T^2 \\cdot d_k)",
    },
    "grouped_query": {
        "name": "Grouped-Query Attention (GQA)",
        "short": "GQA",
        "h": 4,
        "h_kv": 2,
        "causal": False,
        "windowed": False,
        "cross": False,
        "flash": False,
        "mla": False,
        "delta": False,
        "kv_eq_single": "O(2 \\cdot h_{kv} \\cdot T \\cdot d_k)",
        "mem_eq_single": "O(h \\cdot T^2)",
        "flops_eq_single": "O(h \\cdot T^2 \\cdot d_k)",
    },
    "windowed": {
        "name": "Windowed (Local) Attention",
        "short": "Windowed",
        "h": 2,
        "h_kv": 2,
        "causal": False,
        "windowed": True,
        "cross": False,
        "flash": False,
        "mla": False,
        "delta": False,
        "kv_eq_single": "O(2 \\cdot h \\cdot W \\cdot d_k)",
        "mem_eq_single": "O(h \\cdot T \\cdot W)",
        "flops_eq_single": "O(h \\cdot T \\cdot W \\cdot d_k)",
    },
    "flash_attention": {
        "name": "Flash Attention",
        "short": "Flash",
        "h": 2,
        "h_kv": 2,
        "causal": False,
        "windowed": False,
        "cross": False,
        "flash": True,
        "mla": False,
        "delta": False,
        "kv_eq_single": "O(2 \\cdot h \\cdot T \\cdot d_k)",
        "mem_eq_single": "O(B_r \\cdot d)",
        "flops_eq_single": "O(h \\cdot T^2 \\cdot d_k)",
    },
    "deepseek_mla": {
        "name": "DeepSeek MLA",
        "short": "MLA",
        "h": 2,
        "h_kv": 2,
        "causal": False,
        "windowed": False,
        "cross": False,
        "flash": False,
        "mla": True,
        "delta": False,
        "kv_eq_single": "O(T \\cdot d_c)",
        "mem_eq_single": "O(T \\cdot d)",
        "flops_eq_single": "O(h \\cdot T^2 \\cdot d_k)",
    },
    "delta_net": {
        "name": "DeltaNet (KDA)",
        "short": "DeltaNet",
        "h": 2,
        "h_kv": 2,
        "causal": True,
        "windowed": False,
        "cross": False,
        "flash": False,
        "mla": False,
        "delta": True,
        "kv_eq_single": "O(h \\cdot d_k^2)",
        "mem_eq_single": "O(h \\cdot d_k^2)",
        "flops_eq_single": "O(h \\cdot T \\cdot d_k^2)",
    },
}


# ---------------------------------------------------------------------------
# Parallelism Citations
# ---------------------------------------------------------------------------

PARALLELISM_CITATIONS: dict[str, list[dict[str, Any]]] = {
    "tp": [
        {
            "authors": "Shoeybi et al.",
            "year": 2019,
            "title": "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism",
            "venue": "arXiv:1909.08053",
            "url": "https://arxiv.org/abs/1909.08053",
        },
        {
            "authors": "Korthikanti et al.",
            "year": 2022,
            "title": "Reducing Activation Recomputation in Large Transformer Models (TP + SP)",
            "venue": "MLSys 2023",
            "url": "https://arxiv.org/abs/2205.05198",
        },
    ],
    "cp": [
        {
            "authors": "Liu et al.",
            "year": 2023,
            "title": "Ring Attention with Blockwise Transformers for Near-Infinite Context",
            "venue": "ICLR 2024",
            "url": "https://arxiv.org/abs/2310.01889",
        },
        {
            "authors": "Jacobs et al.",
            "year": 2023,
            "title": "DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models",
            "venue": "arXiv:2309.14509",
            "url": "https://arxiv.org/abs/2309.14509",
        },
        {
            "authors": "Brandon et al.",
            "year": 2023,
            "title": "Striped Attention: Faster Ring Attention for Causal Transformers",
            "venue": "arXiv:2311.09431",
            "url": "https://arxiv.org/abs/2311.09431",
        },
    ],
    "kvcp": [
        {
            "authors": "Dao et al.",
            "year": 2023,
            "title": "Flash-Decoding for Long-Context Inference (Split-KV Online Softmax)",
            "venue": "Stanford CRFM / PyTorch",
            "url": "https://crfm.stanford.edu/2023/10/12/flashdecoding.html",
        },
        {
            "authors": "Acharya et al.",
            "year": 2024,
            "title": "Star Attention: Efficient LLM Inference over Long Sequences",
            "venue": "arXiv:2411.17116",
            "url": "https://arxiv.org/abs/2411.17116",
        },
        {
            "authors": "Bhatia et al. (NVIDIA)",
            "year": 2025,
            "title": "Helix Parallelism: Rethinking Sharding Strategies for Interactive Multi-Million-Token LLM Decoding",
            "venue": "arXiv:2507.07120",
            "url": "https://arxiv.org/abs/2507.07120",
        },
    ],
    "pp": [
        {
            "authors": "Huang et al.",
            "year": 2019,
            "title": "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism",
            "venue": "NeurIPS 2019",
            "url": "https://arxiv.org/abs/1811.06965",
        },
        {
            "authors": "Narayanan et al.",
            "year": 2021,
            "title": "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM (1F1B & Interleaved PP)",
            "venue": "SC 2021",
            "url": "https://arxiv.org/abs/2104.04473",
        },
    ],
    "ep": [
        {
            "authors": "Lepikhin et al.",
            "year": 2020,
            "title": "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding",
            "venue": "ICLR 2021",
            "url": "https://arxiv.org/abs/2006.16668",
        },
        {
            "authors": "DeepSeek-AI",
            "year": 2024,
            "title": "DeepSeek-V3 Technical Report (MLA + DP-Attention + EP-MoE + DualPipe)",
            "venue": "arXiv:2412.19437",
            "url": "https://arxiv.org/abs/2412.19437",
        },
    ],
    "dp_fsdp": [
        {
            "authors": "Rajbhandari et al.",
            "year": 2020,
            "title": "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
            "venue": "SC 2020",
            "url": "https://arxiv.org/abs/1910.02054",
        },
        {
            "authors": "Zhao et al.",
            "year": 2023,
            "title": "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel",
            "venue": "VLDB 2023",
            "url": "https://arxiv.org/abs/2304.11277",
        },
    ],
}


# ---------------------------------------------------------------------------
# 1. TENSOR PARALLELISM (TP = 2)
# ---------------------------------------------------------------------------

def _generate_tp_steps(variant: str, p: dict) -> list[dict]:
    rng = np.random.RandomState(42)
    T, d, d_k = 3, 4, 2
    name = p["name"]

    if p["cross"]:
        words_dec = [["The"], ["cat"]]
        words_enc = [["Le"], ["chat"], ["est"]]
        T_dec, T_enc = 2, 3
        X_dec = np.round(rng.randn(T_dec, d), 1)
        X_enc = np.round(rng.randn(T_enc, d), 1)

        W_Q0 = np.round(rng.randn(d, d_k), 1)
        W_K0 = np.round(rng.randn(d, d_k), 1)
        W_V0 = np.round(rng.randn(d, d_k), 1)
        W_Q1 = np.round(rng.randn(d, d_k), 1)
        W_K1 = np.round(rng.randn(d, d_k), 1)
        W_V1 = np.round(rng.randn(d, d_k), 1)

        Q0, K0, V0 = np.round(X_dec @ W_Q0, 2), np.round(X_enc @ W_K0, 2), np.round(X_enc @ W_V0, 2)
        Q1, K1, V1 = np.round(X_dec @ W_Q1, 2), np.round(X_enc @ W_K1, 2), np.round(X_enc @ W_V1, 2)

        A0 = np.round(_softmax((Q0 @ K0.T) / np.sqrt(d_k)), 3)
        A1 = np.round(_softmax((Q1 @ K1.T) / np.sqrt(d_k)), 3)
        O0, O1 = np.round(A0 @ V0, 2), np.round(A1 @ V1, 2)

        W_O0 = np.round(rng.randn(d_k, d), 1)
        W_O1 = np.round(rng.randn(d_k, d), 1)
        Y0, Y1 = np.round(O0 @ W_O0, 2), np.round(O1 @ W_O1, 2)
        Y_sum = np.round(Y0 + Y1, 2)

        return [
            {
                "title": f"TP Step 1: Replicated Inputs & Head Sharding ({name})",
                "text": "Both TP ranks receive the full Decoder (X_dec) and Encoder (X_enc) embeddings, while projection weights W_Q, W_K, W_V are column-sharded across heads (h/TP per GPU).",
                "rationale": "Megatron-LM column parallelism partitions attention heads cleanly across GPUs so each rank computes independent cross-attention heads with zero communication.",
                "formula": "$$W_Q = [W_{Q,0} \\mid W_{Q,1}],\\; W_K = [W_{K,0} \\mid W_{K,1}]$$",
                "metrics": _metrics([X_dec, X_enc], 0, [], 0, "O((T_{dec}+T_{enc})d)", "O(0)", "O(0)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Head 1)", [_mat("Dec", words_dec), _mat("Enc", words_enc)], "Column Shard 0", "gpu0"),
                    _gpu(1, "GPU 1 (Head 2)", [_mat("Dec", words_dec), _mat("Enc", words_enc)], "Column Shard 1", "gpu1"),
                ],
            },
            {
                "title": "TP Step 2: Column-Parallel Asymmetric Projections",
                "text": "GPU 0 projects Head 1's Q0 (from Decoder) and K0, V0 (from Encoder). GPU 1 independently projects Head 2's Q1, K1, V1. Encoder KV cache is cleanly halved per GPU.",
                "rationale": "Each GPU only stores h/TP of the Encoder KV cache, linearly shrinking KV memory with TP degree.",
                "formula": "$$Q_r = X_{dec} W_{Q,r},\\; K_r = X_{enc} W_{K,r},\\; V_r = X_{enc} W_{V,r}$$",
                "metrics": _metrics([Q0, K0, V0], 2 * T_dec * d * d_k + 4 * T_enc * d * d_k, [K0, V0], 0,
                                    "O(\\frac{h}{TP}(T_{dec}+2T_{enc})d_k)", "O(\\frac{h}{TP}(T_{dec}+2T_{enc})d\\,d_k)",
                                    "O(\\frac{2h}{TP}T_{enc}d_k)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Head 1)", [_mat("Q0 (2×2)", Q0), _mat("K0 (3×2)", K0), _mat("V0 (3×2)", V0)], "KV: 1/TP", "gpu0"),
                    _gpu(1, "GPU 1 (Head 2)", [_mat("Q1 (2×2)", Q1), _mat("K1 (3×2)", K1), _mat("V1 (3×2)", V1)], "KV: 1/TP", "gpu1"),
                ],
            },
            {
                "title": "TP Step 3: Local Cross-Alignment & Context",
                "text": "Each GPU computes cross-attention alignment A_r (2×3) and context O_r (2×2) for its local head without any network traffic.",
                "rationale": "Heads do not interact until the output projection W_O, making the entire quadratic alignment step embarrassingly parallel across TP ranks.",
                "formula": "$$A_r = \\text{softmax}\\!\\left(\\frac{Q_r K_r^T}{\\sqrt{d_k}}\\right),\\; O_r = A_r V_r$$",
                "metrics": _metrics([A0, O0], 4 * T_dec * T_enc * d_k, [K0, V0], 0,
                                    "O(\\frac{h}{TP}T_{dec}T_{enc})", "O(\\frac{h}{TP}T_{dec}T_{enc}d_k)",
                                    "O(\\frac{2h}{TP}T_{enc}d_k)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Head 1)", [_mat("A0 (2×3)", A0), _op("→"), _mat("O0", O0)], "Zero Comm", "gpu0"),
                    _gpu(1, "GPU 1 (Head 2)", [_mat("A1 (2×3)", A1), _op("→"), _mat("O1", O1)], "Zero Comm", "gpu1"),
                ],
            },
            {
                "title": "TP Step 4: Row-Parallel W_O & All-Reduce",
                "text": "W_O is row-sharded into W_O0 and W_O1. Each GPU produces a partial output Y_r = O_r W_Or, then a single All-Reduce sums Y = Y_0 + Y_1 across ranks.",
                "rationale": "Because [O_0 ; O_1] @ [W_O0 ; W_O1]^T = O_0 W_O0 + O_1 W_O1, row-parallelism avoids gathering O_cat and needs just one All-Reduce of size T_dec × d!",
                "formula": "$$Y = \\text{AllReduce}_{\\Sigma}\\!\\left(O_r W_{O,r}\\right) = O_0 W_{O,0} + O_1 W_{O,1}$$",
                "metrics": _metrics([Y0, Y_sum], 2 * T_dec * d_k * d, [K0, V0], Y0.size,
                                    "O(T_{dec} \\cdot d)", "O(\\frac{h}{TP}T_{dec}d_k d)",
                                    "O(\\frac{2h}{TP}T_{enc}d_k)", "O(T_{dec} \\cdot d)", "All-Reduce"),
                "elements": [
                    _gpu(0, "GPU 0", [_mat("Y0 = O0·W_O0", Y0)], "Partial Sum", "gpu0"),
                    _comm("All-Reduce (Σ)", "2·(TP-1)/TP · T_dec·d", "bi"),
                    _gpu(1, "GPU 1", [_mat("Y1 = O1·W_O1", Y1)], "Partial Sum", "gpu1"),
                    _op("="),
                    _mat("Y (Exact Full Output)", Y_sum),
                ],
            },
            {
                "title": "TP Hardware Footprint Summary (Per GPU)",
                "text": f"Per-GPU scaling bounds for {name} under Tensor Parallelism (TP).",
                "rationale": "TP scales compute, activations, and Encoder KV cache linearly by 1/TP at the cost of one All-Reduce per attention layer (requires high-bandwidth NVLink).",
                "formula": "$$\\text{Per-GPU TP Scaling } (TP = P)$$",
                "metrics": _summary_metrics(
                    "O(\\frac{h}{TP} \\cdot T_{dec} T_{enc})",
                    "O(\\frac{h}{TP} \\cdot T_{dec} T_{enc} d_k)",
                    "O(\\frac{2h}{TP} \\cdot T_{enc} d_k)",
                    "O(T_{dec} \\cdot d)",
                    "1× All-Reduce",
                ),
                "elements": [],
            },
        ]

    # Standard / MHA / MQA / GQA / Causal / Windowed / Flash / MLA / DeltaNet
    words = [["The"], ["cat"], ["sat"]]
    X = np.round(rng.randn(T, d), 1)

    if p["mla"]:
        d_c = 2
        W_DKV = np.round(rng.randn(d, d_c), 1)
        C_KV = np.round(X @ W_DKV, 2)
        W_Q0, W_UK0, W_UV0, W_O0 = [np.round(rng.randn(d if i == 0 else d_c, d_k if i < 3 else d), 1) for i in range(4)]
        W_Q1, W_UK1, W_UV1, W_O1 = [np.round(rng.randn(d if i == 0 else d_c, d_k if i < 3 else d), 1) for i in range(4)]
        Q0, K0, V0 = np.round(X @ W_Q0, 2), np.round(C_KV @ W_UK0, 2), np.round(C_KV @ W_UV0, 2)
        Q1, K1, V1 = np.round(X @ W_Q1, 2), np.round(C_KV @ W_UK1, 2), np.round(C_KV @ W_UV1, 2)
        A0 = np.round(_softmax((Q0 @ K0.T) / np.sqrt(d_k)), 3)
        A1 = np.round(_softmax((Q1 @ K1.T) / np.sqrt(d_k)), 3)
        O0, O1 = np.round(A0 @ V0, 2), np.round(A1 @ V1, 2)
        Y0, Y1 = np.round(O0 @ W_O0, 2), np.round(O1 @ W_O1, 2)
        Y_sum = np.round(Y0 + Y1, 2)

        return [
            {
                "title": "TP Step 1: Shared Latent Compression c_KV (Replicated!)",
                "text": "DeepSeek MLA projects X into a single tiny latent cache c_KV shared across ALL heads. Under pure TP, c_KV cannot be head-sharded—so both GPUs replicate c_KV!",
                "rationale": "This is a famous MLA systems nuance: replicating c_KV wastes TP KV memory (though c_KV is already tiny). In DeepSeek-V3 decode, DP-Attention is preferred over TP to avoid duplicating c_KV.",
                "formula": "$$c^{KV} = X W_{DKV} \\quad (\\text{Replicated on all TP ranks})$$",
                "metrics": _metrics([C_KV], 2 * T * d * d_c, [C_KV], 0,
                                    "O(T \\cdot d_c)", "O(T \\cdot d \\cdot d_c)", "O(T \\cdot d_c)\\text{ (dup)}", "O(0)", "None"),
                "elements": [
                    _banner("MLA Caveat: c_KV is shared by all heads → replicated across TP ranks (1× cache per GPU, not 1/TP)", "warn"),
                    _gpu(0, "GPU 0 (Head 1)", [_mat("X", X), _op("→"), _mat("c^{KV} (Dup)", C_KV)], "Replicated c_KV", "warn"),
                    _gpu(1, "GPU 1 (Head 2)", [_mat("X", X), _op("→"), _mat("c^{KV} (Dup)", C_KV)], "Replicated c_KV", "warn"),
                ],
            },
            {
                "title": "TP Step 2: Head-Sharded Latent Expansion (W_UK, W_UV, W_Q)",
                "text": "While c_KV is replicated, the up-projection matrices W_UK, W_UV and query projection W_Q ARE sharded across heads: GPU 0 expands Head 1, GPU 1 expands Head 2.",
                "rationale": "Every TP rank only expands its own h/TP heads, saving both weight memory and compute linearly with TP.",
                "formula": "$$Q_r = X W_{Q,r},\\; K_r = c^{KV} W_{UK,r},\\; V_r = c^{KV} W_{UV,r}$$",
                "metrics": _metrics([Q0, K0, V0], 2 * T * d * d_k + 4 * T * d_c * d_k, [C_KV], 0,
                                    "O(\\frac{h}{TP}T d_k)", "O(\\frac{h}{TP}T(d + 2d_c)d_k)", "O(T \\cdot d_c)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Head 1)", [_mat("Q0", Q0), _mat("K0", K0), _mat("V0", V0)], "Column Shard 0", "gpu0"),
                    _gpu(1, "GPU 1 (Head 2)", [_mat("Q1", Q1), _mat("K1", K1), _mat("V1", V1)], "Column Shard 1", "gpu1"),
                ],
            },
            {
                "title": "TP Step 3: Local Head Attention",
                "text": "Each GPU independently computes scaled dot-product attention A_r and head context O_r for its assigned head slice.",
                "rationale": "Zero inter-GPU communication during scoring and value aggregation.",
                "formula": "$$O_r = \\text{softmax}\\!\\left(\\frac{Q_r K_r^T}{\\sqrt{d_k}}\\right) V_r$$",
                "metrics": _metrics([A0, O0], 4 * T * T * d_k, [C_KV], 0,
                                    "O(\\frac{h}{TP}T^2)", "O(\\frac{h}{TP}T^2 d_k)", "O(T \\cdot d_c)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Head 1)", [_mat("A0", A0), _op("→"), _mat("O0", O0)], "Local Compute", "gpu0"),
                    _gpu(1, "GPU 1 (Head 2)", [_mat("A1", A1), _op("→"), _mat("O1", O1)], "Local Compute", "gpu1"),
                ],
            },
            {
                "title": "TP Step 4: Row-Parallel W_O & All-Reduce",
                "text": "Each GPU projects its local context O_r through its row-shard W_Or, then All-Reduce sums partial tensors Y_0 + Y_1 = Y.",
                "rationale": "Exact single-GPU output reconstructed with one All-Reduce of volume O(T·d).",
                "formula": "$$Y = \\text{AllReduce}_{\\Sigma}(O_r W_{O,r})$$",
                "metrics": _metrics([Y0, Y_sum], 2 * T * d_k * d, [C_KV], Y0.size,
                                    "O(T \\cdot d)", "O(\\frac{h}{TP}T d_k d)", "O(T \\cdot d_c)", "O(T \\cdot d)", "All-Reduce"),
                "elements": [
                    _gpu(0, "GPU 0", [_mat("Y0", Y0)], "Partial Sum", "gpu0"),
                    _comm("All-Reduce (Σ)", "2·(TP-1)/TP · T·d", "bi"),
                    _gpu(1, "GPU 1", [_mat("Y1", Y1)], "Partial Sum", "gpu1"),
                    _op("="),
                    _mat("Y (Exact Output)", Y_sum),
                ],
            },
            {
                "title": "TP Hardware Footprint Summary (Per GPU)",
                "text": "Per-GPU scaling bounds for DeepSeek MLA under Tensor Parallelism (TP).",
                "rationale": "Compute and W_UK/W_UV/W_Q/W_O weights scale by 1/TP, but compressed cache c_KV stays O(T·d_c) per GPU because it is shared across heads.",
                "formula": "$$\\text{Per-GPU TP Scaling (MLA)}$$",
                "metrics": _summary_metrics(
                    "O(T \\cdot d)",
                    "O(\\frac{h}{TP} \\cdot T^2 d_k)",
                    "O(T \\cdot d_c)\\text{ (rep.)}",
                    "O(T \\cdot d)",
                    "1× All-Reduce",
                ),
                "elements": [],
            },
        ]

    if p["delta"]:
        T_d = 2
        words_d = [["The"], ["cat"]]
        X_d = np.round(rng.randn(T_d, d), 1)
        W_Q0, W_K0, W_V0, W_O0 = [np.round(rng.randn(d if i < 3 else d_k, d_k if i < 3 else d), 1) for i in range(4)]
        W_Q1, W_K1, W_V1, W_O1 = [np.round(rng.randn(d if i < 3 else d_k, d_k if i < 3 else d), 1) for i in range(4)]
        Q0, K0, V0 = np.round(X_d @ W_Q0, 2), np.round(X_d @ W_K0, 2), np.round(X_d @ W_V0, 2)
        Q1, K1, V1 = np.round(X_d @ W_Q1, 2), np.round(X_d @ W_K1, 2), np.round(X_d @ W_V1, 2)
        gamma = 0.9
        S0_1 = np.round(K0[0:1].T @ V0[0:1], 2)
        S0_2 = np.round(gamma * S0_1 + K0[1:2].T @ V0[1:2], 2)
        O0_2 = np.round(Q0[1:2] @ S0_2, 2)

        S1_1 = np.round(K1[0:1].T @ V1[0:1], 2)
        S1_2 = np.round(gamma * S1_1 + K1[1:2].T @ V1[1:2], 2)
        O1_2 = np.round(Q1[1:2] @ S1_2, 2)

        Y0, Y1 = np.round(O0_2 @ W_O0, 2), np.round(O1_2 @ W_O1, 2)
        Y_sum = np.round(Y0 + Y1, 2)

        return [
            {
                "title": "TP Step 1: Head-Sharded Projections (DeltaNet)",
                "text": "DeltaNet shards its recurrent heads across TP ranks. GPU 0 projects Head 1's (Q0, K0, V0) and GPU 1 projects Head 2's (Q1, K1, V1).",
                "rationale": "Each head in DeltaNet owns an independent d_k × d_k fast-weight state matrix S, making head-level TP completely communication-free during recurrence.",
                "formula": "$$Q_r, K_r, V_r = X W_{Q,r},\\; X W_{K,r},\\; X W_{V,r}$$",
                "metrics": _metrics([Q0, K0, V0], 3 * 2 * T_d * d * d_k, [], 0,
                                    "O(\\frac{h}{TP}T d_k)", "O(\\frac{h}{TP}T d d_k)", "O(0)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Head 1)", [_mat("Tokens", words_d), _mat("Q0", Q0), _mat("K0", K0), _mat("V0", V0)], "Head 1", "gpu0"),
                    _gpu(1, "GPU 1 (Head 2)", [_mat("Tokens", words_d), _mat("Q1", Q1), _mat("K1", K1), _mat("V1", V1)], "Head 2", "gpu1"),
                ],
            },
            {
                "title": "TP Step 2: Independent Per-GPU Recurrent State Updates",
                "text": "GPU 0 updates its local hidden state S^(h1) across t=1,2 while GPU 1 updates S^(h2) simultaneously—zero cross-GPU synchronization during the recurrence!",
                "rationale": "Per-GPU recurrent state memory drops cleanly by 1/TP: each GPU stores only (h/TP) × d_k^2 state elements.",
                "formula": "$$S_t^{(r)} = \\gamma S_{t-1}^{(r)} + k_{t,r}^T v_{t,r},\\quad o_{t,r} = q_{t,r} S_t^{(r)}$$",
                "metrics": _metrics([S0_2, O0_2], 4 * d_k * d_k, [S0_2], 0,
                                    "O(\\frac{h}{TP} d_k^2)", "O(\\frac{h}{TP} T d_k^2)", "O(\\frac{h}{TP} d_k^2)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Head 1)", [_mat("S_2^(h1)", S0_2), _op("→"), _mat("o_2^(h1)", O0_2)], "State: 1/TP", "gpu0"),
                    _gpu(1, "GPU 1 (Head 2)", [_mat("S_2^(h2)", S1_2), _op("→"), _mat("o_2^(h2)", O1_2)], "State: 1/TP", "gpu1"),
                ],
            },
            {
                "title": "TP Step 3: Row-Parallel W_O & All-Reduce",
                "text": "Each GPU maps its head output through its row shard W_Or, then a single All-Reduce sums partial residuals into the exact output y_2.",
                "rationale": "Only 1 All-Reduce of size O(T·d) is needed per DeltaNet layer, identical to standard Megatron-LM TP.",
                "formula": "$$y_2 = \\text{AllReduce}_{\\Sigma}(o_{2,r} W_{O,r})$$",
                "metrics": _metrics([Y0, Y_sum], 2 * d_k * d, [S0_2], Y0.size,
                                    "O(d)", "O(\\frac{h}{TP} d_k d)", "O(\\frac{h}{TP} d_k^2)", "O(T \\cdot d)", "All-Reduce"),
                "elements": [
                    _gpu(0, "GPU 0", [_mat("y0", Y0)], "Partial Sum", "gpu0"),
                    _comm("All-Reduce (Σ)", "2·(TP-1)/TP · T·d", "bi"),
                    _gpu(1, "GPU 1", [_mat("y1", Y1)], "Partial Sum", "gpu1"),
                    _op("="),
                    _mat("y_2 (Exact)", Y_sum),
                ],
            },
            {
                "title": "TP Hardware Footprint Summary (Per GPU)",
                "text": "Per-GPU scaling bounds for DeltaNet under Tensor Parallelism (TP).",
                "rationale": "State memory, weights, and linear FLOPs all scale cleanly by 1/TP with one All-Reduce per layer.",
                "formula": "$$\\text{Per-GPU TP Scaling (DeltaNet)}$$",
                "metrics": _summary_metrics(
                    "O(\\frac{h}{TP} d_k^2)",
                    "O(\\frac{h}{TP} T d_k^2)",
                    "O(\\frac{h}{TP} d_k^2)",
                    "O(T \\cdot d)",
                    "1× All-Reduce",
                ),
                "elements": [],
            },
        ]

    # GQA (4 Q heads, 2 KV groups -> clean TP=2 split!)
    if variant == "grouped_query":
        rng_g = np.random.RandomState(11)
        Qs = [np.round(X @ rng_g.randn(d, d_k), 2) for _ in range(4)]
        K1, V1, K2, V2 = [np.round(X @ rng_g.randn(d, d_k), 2) for _ in range(4)]
        A1 = np.round(_softmax((Qs[0] @ K1.T) / np.sqrt(d_k)), 3)
        A2 = np.round(_softmax((Qs[1] @ K1.T) / np.sqrt(d_k)), 3)
        A3 = np.round(_softmax((Qs[2] @ K2.T) / np.sqrt(d_k)), 3)
        A4 = np.round(_softmax((Qs[3] @ K2.T) / np.sqrt(d_k)), 3)
        O_g0 = np.concatenate((np.round(A1 @ V1, 2), np.round(A2 @ V1, 2)), axis=1)
        O_g1 = np.concatenate((np.round(A3 @ V2, 2), np.round(A4 @ V2, 2)), axis=1)
        W_O0 = np.round(rng_g.randn(d_k * 2, d), 1)
        W_O1 = np.round(rng_g.randn(d_k * 2, d), 1)
        Y0, Y1 = np.round(O_g0 @ W_O0, 2), np.round(O_g1 @ W_O1, 2)
        Y_sum = np.round(Y0 + Y1, 2)

        return [
            {
                "title": "TP Step 1: Group-Aligned Head Sharding (4 Q, 2 KV → TP=2)",
                "text": "GQA partitions cleanly by KV groups when TP ≤ h_kv! GPU 0 owns Group 1 (Q1, Q2 + K1, V1) and GPU 1 owns Group 2 (Q3, Q4 + K2, V2).",
                "rationale": "If TP > h_kv (e.g., TP=8 on an h_kv=4 model), KV heads must be replicated across TP/h_kv ranks. Keeping TP ≤ h_kv guarantees zero KV duplication.",
                "formula": "$$\\text{GPU } 0: (Q_{1..2}, K_1, V_1),\\quad \\text{GPU } 1: (Q_{3..4}, K_2, V_2)$$",
                "metrics": _metrics([Qs[0], Qs[1], K1, V1], 4 * 2 * T * d * d_k, [K1, V1], 0,
                                    "O(\\frac{h+2h_{kv}}{TP} T d_k)", "O(\\frac{h+2h_{kv}}{TP} T d d_k)",
                                    "O(\\frac{2h_{kv}}{TP} T d_k)", "O(0)", "None"),
                "elements": [
                    _banner("GQA Rule: Clean KV sharding when TP ≤ h_kv; if TP > h_kv, KV heads replicate!", "info"),
                    _gpu(0, "GPU 0 (Group 1)", [_mat("Q1", Qs[0]), _mat("Q2", Qs[1]), _mat("K1", K1), _mat("V1", V1)], "h_kv/TP = 1", "gpu0"),
                    _gpu(1, "GPU 1 (Group 2)", [_mat("Q3", Qs[2]), _mat("Q4", Qs[3]), _mat("K2", K2), _mat("V2", V2)], "h_kv/TP = 1", "gpu1"),
                ],
            },
            {
                "title": "TP Step 2: Local Group Attention & Context",
                "text": "Each GPU evaluates softmax and context vectors for its local 2 Query heads against its local KV group—completely independently.",
                "rationale": "No KV exchange is needed between GPUs because each query group stays co-located with its shared K/V pair.",
                "formula": "$$O_{\\text{grp},r} = [A_{2r+1} V_{r+1} \\; ; \\; A_{2r+2} V_{r+1}]$$",
                "metrics": _metrics([A1, A2, O_g0], 2 * 4 * T * T * d_k, [K1, V1], 0,
                                    "O(\\frac{h}{TP} T^2)", "O(\\frac{h}{TP} T^2 d_k)",
                                    "O(\\frac{2h_{kv}}{TP} T d_k)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Group 1)", [_mat("A1", A1), _mat("A2", A2), _op("→"), _mat("O_grp0 (3×4)", O_g0)], "Zero Comm", "gpu0"),
                    _gpu(1, "GPU 1 (Group 2)", [_mat("A3", A3), _mat("A4", A4), _op("→"), _mat("O_grp1 (3×4)", O_g1)], "Zero Comm", "gpu1"),
                ],
            },
            {
                "title": "TP Step 3: Row-Parallel W_O & All-Reduce",
                "text": "Row-parallel W_O produces partial outputs Y_0 and Y_1 on each GPU, summed via a single All-Reduce to reconstruct the exact GQA output Y.",
                "rationale": "All-Reduce volume O(T·d) is independent of head count h and KV group count h_kv.",
                "formula": "$$Y = \\text{AllReduce}_{\\Sigma}(O_{\\text{grp},r} W_{O,r})$$",
                "metrics": _metrics([Y0, Y_sum], 2 * T * (2 * d_k) * d, [K1, V1], Y0.size,
                                    "O(T \\cdot d)", "O(\\frac{h}{TP} T d_k d)",
                                    "O(\\frac{2h_{kv}}{TP} T d_k)", "O(T \\cdot d)", "All-Reduce"),
                "elements": [
                    _gpu(0, "GPU 0", [_mat("Y0", Y0)], "Partial Sum", "gpu0"),
                    _comm("All-Reduce (Σ)", "2·(TP-1)/TP · T·d", "bi"),
                    _gpu(1, "GPU 1", [_mat("Y1", Y1)], "Partial Sum", "gpu1"),
                    _op("="),
                    _mat("Y (Exact GQA)", Y_sum),
                ],
            },
            {
                "title": "TP Hardware Footprint Summary (Per GPU)",
                "text": "Per-GPU scaling bounds for Grouped-Query Attention (GQA) under TP.",
                "rationale": "Ideal TP scaling up to TP = h_kv; beyond that, switch extra GPUs to KVCP or DP to avoid replicating KV caches.",
                "formula": "$$\\text{Per-GPU TP Scaling (GQA, } TP \\le h_{kv}\\text{)}$$",
                "metrics": _summary_metrics(
                    "O(\\frac{h}{TP} T^2)",
                    "O(\\frac{h}{TP} T^2 d_k)",
                    "O(\\frac{2h_{kv}}{TP} T d_k)",
                    "O(T \\cdot d)",
                    "1× All-Reduce",
                ),
                "elements": [],
            },
        ]

    # MQA (2 Q heads, 1 shared KV -> KV MUST BE REPLICATED!)
    if variant == "multi_query":
        W_Q0, W_K, W_V = [np.round(rng.randn(d, d_k), 1) for _ in range(3)]
        rng2 = np.random.RandomState(99)
        W_Q1 = np.round(rng2.randn(d, d_k), 1)
        W_O0 = np.round(rng2.randn(d_k, d), 1)
        W_O1 = np.round(rng2.randn(d_k, d), 1)

        Q0, Q1 = np.round(X @ W_Q0, 2), np.round(X @ W_Q1, 2)
        K_s, V_s = np.round(X @ W_K, 2), np.round(X @ W_V, 2)
        A0 = np.round(_softmax((Q0 @ K_s.T) / np.sqrt(d_k)), 3)
        A1 = np.round(_softmax((Q1 @ K_s.T) / np.sqrt(d_k)), 3)
        O0, O1 = np.round(A0 @ V_s, 2), np.round(A1 @ V_s, 2)
        Y0, Y1 = np.round(O0 @ W_O0, 2), np.round(O1 @ W_O1, 2)
        Y_sum = np.round(Y0 + Y1, 2)

        return [
            {
                "title": "TP Step 1: Sharded Queries + REPLICATED Shared K, V (MQA)",
                "text": "MQA has only h_kv = 1 shared K/V head! While Query heads Q1 and Q2 shard across GPU 0 and GPU 1, the single K and V matrices MUST be duplicated on every TP rank.",
                "rationale": "This KV replication under TP is a major reason modern LLMs (Llama-2/3, Mistral) prefer GQA (h_kv = 8) over MQA (h_kv = 1) when scaling to TP=8!",
                "formula": "$$\\text{GPU } r: Q_r = X W_{Q,r},\\quad K,V \\text{ replicated } (h_{kv}=1 < TP)$$",
                "metrics": _metrics([Q0, K_s, V_s], 3 * 2 * T * d * d_k, [K_s, V_s], 0,
                                    "O((\\frac{h}{TP}+2)T d_k)", "O((\\frac{h}{TP}+2)T d d_k)",
                                    "O(2 T d_k)\\text{ (dup)}", "O(0)", "None"),
                "elements": [
                    _banner("MQA + TP Bottleneck: h_kv = 1 cannot be sharded across TP GPUs → K, V cache is replicated on every rank!", "warn"),
                    _gpu(0, "GPU 0 (Q Head 1)", [_mat("Q1", Q0), _mat("K (Dup)", K_s), _mat("V (Dup)", V_s)], "KV Replicated!", "warn"),
                    _gpu(1, "GPU 1 (Q Head 2)", [_mat("Q2", Q1), _mat("K (Dup)", K_s), _mat("V (Dup)", V_s)], "KV Replicated!", "warn"),
                ],
            },
            {
                "title": "TP Step 2: Local Attention Against Replicated KV",
                "text": "Each GPU computes its Query head's softmax weights and output context against its local replica of Shared K and Shared V.",
                "rationale": "Attention compute still scales by 1/TP, even though KV cache memory does not decrease with TP.",
                "formula": "$$A_r = \\text{softmax}(Q_r K^T / \\sqrt{d_k}),\\; O_r = A_r V$$",
                "metrics": _metrics([A0, O0], 4 * T * T * d_k, [K_s, V_s], 0,
                                    "O(\\frac{h}{TP} T^2)", "O(\\frac{h}{TP} T^2 d_k)",
                                    "O(2 T d_k)\\text{ (dup)}", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Head 1)", [_mat("A1", A0), _op("→"), _mat("O1", O0)], "Zero Comm", "gpu0"),
                    _gpu(1, "GPU 1 (Head 2)", [_mat("A2", A1), _op("→"), _mat("O2", O1)], "Zero Comm", "gpu1"),
                ],
            },
            {
                "title": "TP Step 3: Row-Parallel W_O & All-Reduce",
                "text": "Each GPU multiplies its head output by its row shard W_Or and All-Reduces the partial tensors to form Y.",
                "rationale": "Note: In backward pass, W_K and W_V gradients also need synchronization since K, V were replicated.",
                "formula": "$$Y = \\text{AllReduce}_{\\Sigma}(O_r W_{O,r})$$",
                "metrics": _metrics([Y0, Y_sum], 2 * T * d_k * d, [K_s, V_s], Y0.size,
                                    "O(T \\cdot d)", "O(\\frac{h}{TP} T d_k d)",
                                    "O(2 T d_k)\\text{ (dup)}", "O(T \\cdot d)", "All-Reduce"),
                "elements": [
                    _gpu(0, "GPU 0", [_mat("Y0", Y0)], "Partial Sum", "gpu0"),
                    _comm("All-Reduce (Σ)", "2·(TP-1)/TP · T·d", "bi"),
                    _gpu(1, "GPU 1", [_mat("Y1", Y1)], "Partial Sum", "gpu1"),
                    _op("="),
                    _mat("Y (Exact MQA)", Y_sum),
                ],
            },
            {
                "title": "TP Hardware Footprint Summary (Per GPU)",
                "text": "Per-GPU scaling bounds for Multi-Query Attention (MQA) under TP.",
                "rationale": "Q compute scales by 1/TP, but KV cache stays O(2·T·d_k) per GPU due to replication. Pair MQA with KVCP instead to shard KV across GPUs!",
                "formula": "$$\\text{Per-GPU TP Scaling (MQA)}$$",
                "metrics": _summary_metrics(
                    "O(\\frac{h}{TP} T^2)",
                    "O(\\frac{h}{TP} T^2 d_k)",
                    "O(2 T d_k)\\text{ (rep.)}",
                    "O(T \\cdot d)",
                    "1× All-Reduce",
                ),
                "elements": [],
            },
        ]

    # Remaining variants: Bidirectional, Causal, MHA, Windowed, Flash Attention
    W_Q0, W_K0, W_V0, W_O0 = [np.round(rng.randn(d if i < 3 else d_k, d_k if i < 3 else d), 1) for i in range(4)]
    rng2 = np.random.RandomState(99)
    W_Q1, W_K1, W_V1, W_O1 = [np.round(rng2.randn(d if i < 3 else d_k, d_k if i < 3 else d), 1) for i in range(4)]

    Q0, K0, V0 = np.round(X @ W_Q0, 2), np.round(X @ W_K0, 2), np.round(X @ W_V0, 2)
    Q1, K1, V1 = np.round(X @ W_Q1, 2), np.round(X @ W_K1, 2), np.round(X @ W_V1, 2)

    S0 = np.round((Q0 @ K0.T) / np.sqrt(d_k), 2)
    S1 = np.round((Q1 @ K1.T) / np.sqrt(d_k), 2)

    if p["causal"]:
        mask = np.tril(np.ones((T, T)))
        A0 = np.round(_softmax(np.where(mask == 1, S0, -1e9)), 3)
        A1 = np.round(_softmax(np.where(mask == 1, S1, -1e9)), 3)
        attn_note = "Both GPUs apply the lower-triangular causal mask independently to their local heads."
        attn_badge = "Causal Masked"
        mem_eq_attn = "O(\\frac{h}{TP} T^2)"
        flops_eq_attn = "O(\\frac{h}{TP} T^2 d_k)"
        kv_eq = "O(\\frac{2h}{TP} T d_k)"
    elif p["windowed"]:
        mask = np.eye(T) + np.eye(T, k=1) + np.eye(T, k=-1)
        A0 = np.round(_softmax(np.where(mask == 1, S0, -1e9)), 3)
        A1 = np.round(_softmax(np.where(mask == 1, S1, -1e9)), 3)
        attn_note = "Both GPUs apply the local banded sliding-window mask independently on their local heads."
        attn_badge = "Windowed W=3"
        mem_eq_attn = "O(\\frac{h}{TP} T W)"
        flops_eq_attn = "O(\\frac{h}{TP} T W d_k)"
        kv_eq = "O(\\frac{2h}{TP} W d_k)"
    elif p["flash"]:
        A0 = np.round(_softmax(S0), 3)
        A1 = np.round(_softmax(S1), 3)
        attn_note = "Each GPU executes SRAM-tiled FlashAttention independently on its own h/TP heads—never materializing full T×T scores in HBM."
        attn_badge = "SRAM Tiled"
        mem_eq_attn = "O(B_r \\cdot d)"
        flops_eq_attn = "O(\\frac{h}{TP} T^2 d_k)"
        kv_eq = "O(\\frac{2h}{TP} T d_k)"
    else:
        A0 = np.round(_softmax(S0), 3)
        A1 = np.round(_softmax(S1), 3)
        attn_note = "Each GPU computes scaled dot-product softmax and context vectors purely locally for its h/TP heads."
        attn_badge = "Zero Comm"
        mem_eq_attn = "O(\\frac{h}{TP} T^2)"
        flops_eq_attn = "O(\\frac{h}{TP} T^2 d_k)"
        kv_eq = "O(\\frac{2h}{TP} T d_k)"

    O0, O1 = np.round(A0 @ V0, 2), np.round(A1 @ V1, 2)
    Y0, Y1 = np.round(O0 @ W_O0, 2), np.round(O1 @ W_O1, 2)
    Y_sum = np.round(Y0 + Y1, 2)

    return [
        {
            "title": f"TP Step 1: Column-Parallel Q, K, V Sharding ({name})",
            "text": "W_Q, W_K, W_V are partitioned column-wise by attention heads across TP=2 GPUs. Both GPUs receive X and compute half the heads locally.",
            "rationale": "Megatron-LM TP splits heads evenly (h/TP per GPU), halving projection weights, KV cache, and attention compute per device.",
            "formula": "$$Q_r = X W_{Q,r},\\; K_r = X W_{K,r},\\; V_r = X W_{V,r} \\quad (r \\in \\{0, 1\\})$$",
            "metrics": _metrics([Q0, K0, V0], 3 * 2 * T * d * d_k, [K0, V0], 0,
                                "O(\\frac{3h}{TP} T d_k)", "O(\\frac{3h}{TP} T d d_k)", kv_eq, "O(0)", "None"),
            "elements": [
                _gpu(0, "GPU 0 (Head 1)", [_mat("Tokens", words), _mat("Q0", Q0), _mat("K0", K0), _mat("V0", V0)], "Column Shard 0", "gpu0"),
                _gpu(1, "GPU 1 (Head 2)", [_mat("Tokens", words), _mat("Q1", Q1), _mat("K1", K1), _mat("V1", V1)], "Column Shard 1", "gpu1"),
            ],
        },
        {
            "title": f"TP Step 2: Independent Local Attention ({attn_badge})",
            "text": attn_note,
            "rationale": "Because attention heads do not cross-attend to each other, the entire scoring, masking, softmax, and value-weighting stage needs zero GPU-to-GPU communication.",
            "formula": "$$A_r = \\text{softmax}\\!\\left(\\frac{Q_r K_r^T}{\\sqrt{d_k}}\\right),\\; O_r = A_r V_r$$",
            "metrics": _metrics([A0, O0], 4 * T * T * d_k, [K0, V0], 0, mem_eq_attn, flops_eq_attn, kv_eq, "O(0)", "None"),
            "elements": [
                _gpu(0, "GPU 0 (Head 1)", [_mat("A0", A0), _op("→"), _mat("O0", O0)], attn_badge, "gpu0"),
                _gpu(1, "GPU 1 (Head 2)", [_mat("A1", A1), _op("→"), _mat("O1", O1)], attn_badge, "gpu1"),
            ],
        },
        {
            "title": "TP Step 3: Row-Parallel W_O & Single All-Reduce",
            "text": "Output matrix W_O is row-sharded across GPUs. Each GPU computes its partial residual Y_r = O_r W_Or, then a single All-Reduce sums Y_0 + Y_1 = Y.",
            "rationale": "Row-parallelism turns concatenation + matmul into a sum of partial matmuls—avoiding All-Gather of O and synchronizing via one NVLink All-Reduce (or Reduce-Scatter with SP).",
            "formula": "$$Y = \\text{AllReduce}_{\\Sigma}(O_r W_{O,r}) = O_0 W_{O,0} + O_1 W_{O,1}$$",
            "metrics": _metrics([Y0, Y_sum], 2 * T * d_k * d, [K0, V0], Y0.size,
                                "O(T \\cdot d)", "O(\\frac{h}{TP} T d_k d)", kv_eq, "O(T \\cdot d)", "All-Reduce"),
            "elements": [
                _gpu(0, "GPU 0", [_mat("Y0 = O0·W_O0", Y0)], "Partial Sum", "gpu0"),
                _comm("All-Reduce (Σ)", "2·(TP-1)/TP · T·d", "bi"),
                _gpu(1, "GPU 1", [_mat("Y1 = O1·W_O1", Y1)], "Partial Sum", "gpu1"),
                _op("="),
                _mat("Y (Exact Full Output)", Y_sum),
            ],
        },
        {
            "title": "TP Hardware Footprint Summary (Per GPU)",
            "text": f"Per-GPU scaling bounds for {name} under Tensor Parallelism (TP).",
            "rationale": "Ideal inside a single high-bandwidth NVLink node (TP ≤ 8); scales FLOPs, weights, and KV cache by 1/TP with 1 All-Reduce per attention layer.",
            "formula": "$$\\text{Per-GPU TP Scaling } (TP = P)$$",
            "metrics": _summary_metrics(mem_eq_attn, flops_eq_attn, kv_eq, "O(T \\cdot d)", "1× All-Reduce"),
            "elements": [],
        },
    ]


# ---------------------------------------------------------------------------
# 2. CONTEXT PARALLELISM (CP = 2: Ring / Striped / Halo / Latent Ring / Scan)
# ---------------------------------------------------------------------------

def _generate_cp_steps(variant: str, p: dict) -> list[dict]:
    rng = np.random.RandomState(42)
    T, d, d_k = 4, 4, 2
    name = p["name"]
    words = ["The", "cat", "sat", "mat"]
    X = np.round(rng.randn(T, d), 1)
    W_Q = np.round(rng.randn(d, d_k), 1)
    W_K = np.round(rng.randn(d, d_k), 1)
    W_V = np.round(rng.randn(d, d_k), 1)
    W_O = np.round(rng.randn(d_k, d), 1)

    # ---- Cross Attention CP ----
    if p["cross"]:
        words_dec = ["The", "cat"]
        words_enc = ["Le", "chat", "est", "là"]
        T_dec, T_enc = 2, 4
        X_dec = np.round(rng.randn(T_dec, d), 1)
        X_enc = np.round(rng.randn(T_enc, d), 1)
        Q = np.round(X_dec @ W_Q, 2)
        K = np.round(X_enc @ W_K, 2)
        V = np.round(X_enc @ W_V, 2)

        Q0, Q1 = Q[0:1], Q[1:2]
        K0, V0 = K[0:2], V[0:2]
        K1, V1 = K[2:4], V[2:4]

        # Round 1 (local enc shard)
        S0_loc = np.round((Q0 @ K0.T) / np.sqrt(d_k), 2)
        S1_loc = np.round((Q1 @ K1.T) / np.sqrt(d_k), 2)
        # Full cross-attention exact after ring exchange
        S0_full = (Q0 @ K.T) / np.sqrt(d_k)
        S1_full = (Q1 @ K.T) / np.sqrt(d_k)
        O0 = np.round(_softmax(S0_full) @ V, 2)
        O1 = np.round(_softmax(S1_full) @ V, 2)

        return [
            {
                "title": "CP Step 1: Sequence-Sharded Decoder & Encoder (Cross Attention)",
                "text": "Context Parallelism splits both sequences along token length: GPU 0 holds Decoder 'The' + Encoder 'Le, chat'; GPU 1 holds Decoder 'cat' + Encoder 'est, là'.",
                "rationale": "If Encoder KV is short enough to replicate, sharding Decoder Q requires ZERO communication! When Encoder context is huge (e.g., long video/doc), Encoder K,V are also sharded and ring-passed.",
                "formula": "$$Q_r = X_{dec,r} W_Q,\\; K_r = X_{enc,r} W_K,\\; V_r = X_{enc,r} W_V$$",
                "metrics": _metrics([Q0, K0, V0], 2 * 1 * d * d_k + 4 * 2 * d * d_k, [K0, V0], 0,
                                    "O(\\frac{T_{dec}+2T_{enc}}{CP} d_k)", "O(\\frac{T_{dec}+2T_{enc}}{CP} d d_k)",
                                    "O(\\frac{2 T_{enc}}{CP} d_k)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Shard 0)", [_mat("Dec 0", [["The"]]), _mat("Q0", Q0), _mat("K0 (Le,chat)", K0)], "T_enc / CP", "gpu0"),
                    _gpu(1, "GPU 1 (Shard 1)", [_mat("Dec 1", [["cat"]]), _mat("Q1", Q1), _mat("K1 (est,là)", K1)], "T_enc / CP", "gpu1"),
                ],
            },
            {
                "title": "CP Step 2: Ring P2P Exchange of Encoder K, V",
                "text": "Each GPU scores its local Decoder query against its local Encoder KV chunk, then P2P-swaps Encoder (K, V) shards in a Ring to attend to the rest of the Encoder sequence.",
                "rationale": "Online softmax tracks running (m, l) across Encoder chunks so the exact cross-attention output is accumulated without gathering full K, V.",
                "formula": "$$\\text{Ring P2P}: (K_0, V_0) \\leftrightarrow (K_1, V_1)$$",
                "metrics": _metrics([S0_loc, O0], 4 * 1 * T_enc * d_k, [K0, V0], K0.size + V0.size,
                                    "O(\\frac{T_{dec} T_{enc}}{CP^2})", "O(\\frac{T_{dec} T_{enc} d_k}{CP})",
                                    "O(\\frac{2 T_{enc}}{CP} d_k)", "O(2 T_{enc} d_k)", "Ring P2P"),
                "elements": [
                    _gpu(0, "GPU 0", [_mat("Local S0", S0_loc), _op("→"), _mat("Exact O0", O0)], "Online Softmax", "gpu0"),
                    _comm("Ring P2P (K_enc, V_enc)", "Overlap w/ compute", "bi"),
                    _gpu(1, "GPU 1", [_mat("Local S1", S1_loc), _op("→"), _mat("Exact O1", O1)], "Online Softmax", "gpu1"),
                ],
            },
            {
                "title": "CP Hardware Footprint Summary (Per GPU)",
                "text": "Per-GPU scaling bounds for Cross Attention under Context Parallelism (CP).",
                "rationale": "Shards both Decoder activations and Encoder KV cache by 1/CP, overlapping Encoder KV ring communication with compute.",
                "formula": "$$\\text{Per-GPU CP Scaling (Cross Attention)}$$",
                "metrics": _summary_metrics(
                    "O(\\frac{h}{CP^2} T_{dec} T_{enc})",
                    "O(\\frac{h}{CP} T_{dec} T_{enc} d_k)",
                    "O(\\frac{2h}{CP} T_{enc} d_k)",
                    "O(2h \\cdot T_{enc} d_k)",
                    "Ring P2P",
                ),
                "elements": [],
            },
        ]

    # ---- Windowed Attention CP (Halo Exchange!) ----
    if p["windowed"]:
        Q, K, V = np.round(X @ W_Q, 2), np.round(X @ W_K, 2), np.round(X @ W_V, 2)
        Q0, K0, V0 = Q[0:2], K[0:2], V[0:2]
        Q1, K1, V1 = Q[2:4], K[2:4], V[2:4]
        # Halo tokens: boundary token K[1],V[1] sent 0->1, and K[2],V[2] sent 1->0!
        K0_halo = np.vstack([K0, K1[0:1]])  # tokens 0,1,2
        V0_halo = np.vstack([V0, V1[0:1]])
        K1_halo = np.vstack([K0[1:2], K1])  # tokens 1,2,3
        V1_halo = np.vstack([V0[1:2], V1])

        # Local banded masks for each shard with halo
        # GPU 0 tokens [0,1] attending to [0,1,2]: mask [[1,1,0],[1,1,1]]
        m0 = np.array([[1, 1, 0], [1, 1, 1]])
        S0 = (Q0 @ K0_halo.T) / np.sqrt(d_k)
        A0 = np.round(_softmax(np.where(m0 == 1, S0, -1e9)), 3)
        O0 = np.round(A0 @ V0_halo, 2)

        # GPU 1 tokens [2,3] attending to [1,2,3]: mask [[1,1,1],[0,1,1]]
        m1 = np.array([[1, 1, 1], [0, 1, 1]])
        S1 = (Q1 @ K1_halo.T) / np.sqrt(d_k)
        A1 = np.round(_softmax(np.where(m1 == 1, S1, -1e9)), 3)
        O1 = np.round(A1 @ V1_halo, 2)

        return [
            {
                "title": "CP Step 1: Sequence Partitioning (Windowed Attention)",
                "text": "The 4-token sequence splits evenly: GPU 0 owns ['The', 'cat'] and GPU 1 owns ['sat', 'mat']. Projection weights are replicated.",
                "rationale": "Because windowed attention only attends ±W/2 neighbors, tokens far away never interact—meaning GPUs do NOT need a full all-to-all Ring!",
                "formula": "$$X_0 = X_{0:T/2},\\quad X_1 = X_{T/2:T}$$",
                "metrics": _metrics([Q0, K0, V0], 3 * 2 * 2 * d * d_k, [K0, V0], 0,
                                    "O(\\frac{T}{CP} d_k)", "O(\\frac{T}{CP} d d_k)", "O(\\frac{2T}{CP} d_k)", "O(0)", "None"),
                "elements": [
                    _banner("Windowed CP Superpower: Only boundary Halo tokens (W/2) are exchanged—NO full Ring needed!", "good"),
                    _gpu(0, "GPU 0 (Tokens 0–1)", [_mat("Tokens", [["The"], ["cat"]]), _mat("K0", K0)], "Local Shard 0", "gpu0"),
                    _gpu(1, "GPU 1 (Tokens 2–3)", [_mat("Tokens", [["sat"], ["mat"]]), _mat("K1", K1)], "Local Shard 1", "gpu1"),
                ],
            },
            {
                "title": "CP Step 2: Nearest-Neighbor Halo Exchange (O(W) Comm!)",
                "text": "GPU 0 sends ONLY its boundary token K[1], V[1] ('cat') to GPU 1; GPU 1 sends ONLY K[2], V[2] ('sat') to GPU 0. Non-adjacent ranks communicate zero bytes!",
                "rationale": "Communication volume is O(W·d_k) instead of O(T·d_k)—independent of total sequence length T! This makes sliding-window attention scale almost linearly across hundreds of CP GPUs.",
                "formula": "$$\\text{Halo}_{0\\to 1} = (K_{T/2-W/2:T/2}, V),\\quad \\text{Comm} = O(h \\cdot W \\cdot d_k)$$",
                "metrics": _metrics([K0_halo, V0_halo], 0, [K0, V0], 4 * d_k,
                                    "O((\\frac{T}{CP}+W) d_k)", "O(0)", "O(\\frac{2T}{CP} d_k)", "O(W \\cdot d_k)", "Halo P2P"),
                "elements": [
                    _gpu(0, "GPU 0 (+ Halo t2)", [_mat("K0 + K[2]", K0_halo)], "+1 Halo Token", "gpu0"),
                    _comm("Halo P2P (W/2)", "Only boundary tokens!", "bi"),
                    _gpu(1, "GPU 1 (+ Halo t1)", [_mat("K[1] + K1", K1_halo)], "+1 Halo Token", "gpu1"),
                ],
            },
            {
                "title": "CP Step 3: Exact Local Windowed Softmax & Context",
                "text": "With the 1-token halo appended, each GPU computes exact banded attention A_r and context O_r locally with zero further communication.",
                "rationale": "Output projection Y_r = O_r W_O also stays local per sequence shard—no All-Reduce at the end of the layer!",
                "formula": "$$O_r = \\text{softmax}\\!\\left(\\text{Mask}_W(Q_r K_{r,\\text{halo}}^T / \\sqrt{d_k})\\right) V_{r,\\text{halo}}$$",
                "metrics": _metrics([A0, O0], 4 * 2 * 3 * d_k, [K0, V0], 0,
                                    "O(\\frac{T}{CP} W)", "O(\\frac{T}{CP} W d_k)", "O(\\frac{2T}{CP} d_k)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Exact t0–t1)", [_mat("A0 (2×3)", A0), _op("→"), _mat("O0", O0)], "Exact Local", "gpu0"),
                    _gpu(1, "GPU 1 (Exact t2–t3)", [_mat("A1 (2×3)", A1), _op("→"), _mat("O1", O1)], "Exact Local", "gpu1"),
                ],
            },
            {
                "title": "CP Hardware Footprint Summary (Per GPU)",
                "text": "Per-GPU scaling bounds for Windowed Attention under Context Parallelism (CP).",
                "rationale": "Near-ideal scaling: only O(W·d_k) neighbor-only Halo P2P communication regardless of how long sequence T grows!",
                "formula": "$$\\text{Per-GPU CP Scaling (Windowed Halo)}$$",
                "metrics": _summary_metrics(
                    "O(\\frac{h}{CP} T W)",
                    "O(\\frac{h}{CP} T W d_k)",
                    "O(\\frac{2h}{CP} W d_k)",
                    "O(2h \\cdot W d_k)",
                    "Halo P2P",
                ),
                "elements": [],
            },
        ]

    # ---- DeepSeek MLA CP (Latent Ring!) ----
    if p["mla"]:
        d_c = 2
        W_DKV = np.round(rng.randn(d, d_c), 1)
        W_UK = np.round(rng.randn(d_c, d_k), 1)
        W_UV = np.round(rng.randn(d_c, d_k), 1)

        X0, X1 = X[0:2], X[2:4]
        Q0, Q1 = np.round(X0 @ W_Q, 2), np.round(X1 @ W_Q, 2)
        C0, C1 = np.round(X0 @ W_DKV, 2), np.round(X1 @ W_DKV, 2)

        # Full exact attention using all C_KV
        C_all = np.vstack([C0, C1])
        K_all = np.round(C_all @ W_UK, 2)
        V_all = np.round(C_all @ W_UV, 2)
        O0 = np.round(_softmax((Q0 @ K_all.T) / np.sqrt(d_k)) @ V_all, 2)
        O1 = np.round(_softmax((Q1 @ K_all.T) / np.sqrt(d_k)) @ V_all, 2)

        return [
            {
                "title": "CP Step 1: Sequence-Sharded Latent Compression c_KV",
                "text": "The sequence splits across CP=2 GPUs. Each GPU compresses its local tokens into a tiny latent cache chunk: c_KV^(0) on GPU 0 and c_KV^(1) on GPU 1.",
                "rationale": "Unlike TP (which replicates c_KV), CP shards c_KV cleanly along the token axis: each GPU stores only (T/CP) × d_c!",
                "formula": "$$c_r^{KV} = X_r W_{DKV} \\in \\mathbb{R}^{(T/CP) \\times d_c}$$",
                "metrics": _metrics([Q0, C0], 2 * 2 * d * (d_c + d_k), [C0], 0,
                                    "O(\\frac{T}{CP} d_c)", "O(\\frac{T}{CP} d d_c)", "O(\\frac{T}{CP} d_c)", "O(0)", "None"),
                "elements": [
                    _banner("MLA + CP Synergy: Ring-passing compressed c_KV cuts CP network bandwidth by ~10–20× vs full K, V!", "good"),
                    _gpu(0, "GPU 0 (Tokens 0–1)", [_mat("Q0", Q0), _mat("c_KV^(0)", C0)], "T/CP Latent", "gpu0"),
                    _gpu(1, "GPU 1 (Tokens 2–3)", [_mat("Q1", Q1), _mat("c_KV^(1)", C1)], "T/CP Latent", "gpu1"),
                ],
            },
            {
                "title": "CP Step 2: Latent-Space Ring P2P Exchange",
                "text": "Instead of shipping huge expanded K, V matrices around the ring, GPUs exchange ONLY the compressed c_KV chunks (d_c per token), then up-project locally!",
                "rationale": "Communication volume drops from O(2·h·T·d_k) to O(T·d_c), easily hidden behind local attention compute even over slower inter-node interconnects.",
                "formula": "$$\\text{Ring P2P}(c_r^{KV}) \\longrightarrow K_{remote} = c_{remote}^{KV} W_{UK},\\; V_{remote} = c_{remote}^{KV} W_{UV}$$",
                "metrics": _metrics([C0, C1], 4 * 2 * d_c * d_k, [C0], C0.size,
                                    "O(\\frac{T}{CP} d_k)", "O(\\frac{T}{CP} d_c d_k)", "O(\\frac{T}{CP} d_c)", "O(T \\cdot d_c)", "Latent Ring P2P"),
                "elements": [
                    _gpu(0, "GPU 0", [_mat("Recv c_KV^(1)", C1)], "Expand Locally", "gpu0"),
                    _comm("Latent Ring P2P", "Only c_KV: O(T·d_c)!", "bi"),
                    _gpu(1, "GPU 1", [_mat("Recv c_KV^(0)", C0)], "Expand Locally", "gpu1"),
                ],
            },
            {
                "title": "CP Step 3: Online-Softmax Merge Across Latent Chunks",
                "text": "Each GPU merges local + remote attention blocks using online softmax (m, l) to produce exact outputs O_0 and O_1, then applies W_O locally with zero All-Reduce.",
                "rationale": "Exact mathematical equivalence to full single-GPU MLA, with both 1/CP latent KV memory and drastically reduced CP network volume.",
                "formula": "$$O_r = \\text{OnlineMerge}\\big(\\text{Attn}(Q_r, c_0^{KV}),\\; \\text{Attn}(Q_r, c_1^{KV})\\big)$$",
                "metrics": _metrics([O0], 4 * 2 * T * d_k, [C0], 0,
                                    "O(\\frac{T}{CP} d_k)", "O(\\frac{h}{CP} T^2 d_k)", "O(\\frac{T}{CP} d_c)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Exact t0–t1)", [_mat("O0 (2×2)", O0)], "Exact Output", "gpu0"),
                    _gpu(1, "GPU 1 (Exact t2–t3)", [_mat("O1 (2×2)", O1)], "Exact Output", "gpu1"),
                ],
            },
            {
                "title": "CP Hardware Footprint Summary (Per GPU)",
                "text": "Per-GPU scaling bounds for DeepSeek MLA under Context Parallelism (CP).",
                "rationale": "One of the highest-synergy combinations in modern LLMs: compressed c_KV shrinks both per-GPU KV cache and inter-GPU CP communication!",
                "formula": "$$\\text{Per-GPU CP Scaling (MLA Latent Ring)}$$",
                "metrics": _summary_metrics(
                    "O(\\frac{T}{CP} d)",
                    "O(\\frac{h}{CP} T^2 d_k)",
                    "O(\\frac{T}{CP} d_c)",
                    "O(T \\cdot d_c)",
                    "Latent Ring P2P",
                ),
                "elements": [],
            },
        ]

    # ---- DeltaNet CP (Chunked Parallel Prefix Scan!) ----
    if p["delta"]:
        Q, K, V = np.round(X @ W_Q, 2), np.round(X @ W_K, 2), np.round(X @ W_V, 2)
        gamma = 0.9
        # Chunk 0 on GPU 0 (t=0, 1)
        S0_1 = np.round(K[0:1].T @ V[0:1], 2)
        S_chunk0 = np.round(gamma * S0_1 + K[1:2].T @ V[1:2], 2)  # final state of chunk 0
        O0_0 = np.round(Q[0:1] @ S0_1, 2)
        O0_1 = np.round(Q[1:2] @ S_chunk0, 2)
        O0 = np.vstack([O0_0, O0_1])

        # Chunk 1 on GPU 1 (t=2, 3) - local state starting from 0, then corrected with S_chunk0!
        S1_loc_2 = np.round(K[2:3].T @ V[2:3], 2)
        S1_loc_3 = np.round(gamma * S1_loc_2 + K[3:4].T @ V[3:4], 2)
        # Prefix scan correction: S_2 = gamma * S_chunk0 + S1_loc_2; S_3 = gamma^2 * S_chunk0 + S1_loc_3
        S_2 = np.round(gamma * S_chunk0 + S1_loc_2, 2)
        S_3 = np.round((gamma ** 2) * S_chunk0 + S1_loc_3, 2)
        O1_2 = np.round(Q[2:3] @ S_2, 2)
        O1_3 = np.round(Q[3:4] @ S_3, 2)
        O1 = np.vstack([O1_2, O1_3])

        return [
            {
                "title": "CP Step 1: Parallel Local Chunk Summaries (DeltaNet)",
                "text": "The sequence splits into Chunk 0 (GPU 0: 'The, cat') and Chunk 1 (GPU 1: 'sat, mat'). Both GPUs compute their local chunk state S_chunk starting from 0 in parallel!",
                "rationale": "Because linear recurrence is associative, GPU 1 does NOT have to wait for GPU 0 to process tokens 0..1 before starting local chunk work on tokens 2..3.",
                "formula": "$$S_{\\text{chunk},r} = \\sum_{t \\in \\text{chunk } r} \\gamma^{t_{end}-t} k_t^T v_t$$",
                "metrics": _metrics([S_chunk0, S1_loc_3], 4 * d_k * d_k, [S_chunk0], 0,
                                    "O(h \\cdot d_k^2)", "O(\\frac{h}{CP} T d_k^2)", "O(h \\cdot d_k^2)", "O(0)", "None"),
                "elements": [
                    _banner("DeltaNet CP: No K,V Ring! GPUs only pass a tiny O(d_k²) recurrent state via Prefix Scan!", "good"),
                    _gpu(0, "GPU 0 (Chunk 0: t0–t1)", [_mat("Tokens", [["The"], ["cat"]]), _mat("S_chunk0 (2×2)", S_chunk0)], "Local Chunk", "gpu0"),
                    _gpu(1, "GPU 1 (Chunk 1: t2–t3)", [_mat("Tokens", [["sat"], ["mat"]]), _mat("S_loc1 (2×2)", S1_loc_3)], "Parallel Local", "gpu1"),
                ],
            },
            {
                "title": "CP Step 2: Inter-GPU Prefix Scan of State S (O(d_k²) Comm!)",
                "text": "GPU 0 sends ONLY its compact 2×2 chunk state S_chunk0 to GPU 1 via P2P (or Blelloch tree scan for CP > 2). Communication is constant in sequence length T!",
                "rationale": "Whether each chunk has 4 tokens or 1,000,000 tokens, the boundary state sent between GPUs is ALWAYS just O(h · d_k^2)!",
                "formula": "$$S_{\\text{carry},1} = S_{\\text{chunk},0} \\xrightarrow{\\text{P2P Scan}} \\text{GPU } 1 \\quad (\\text{Size } O(h d_k^2))$$",
                "metrics": _metrics([S_chunk0, S_3], 2 * d_k * d_k, [S_3], S_chunk0.size,
                                    "O(h \\cdot d_k^2)", "O(h \\cdot d_k^2)", "O(h \\cdot d_k^2)", "O(h \\cdot d_k^2)", "Prefix Scan P2P"),
                "elements": [
                    _gpu(0, "GPU 0", [_mat("S_chunk0", S_chunk0)], "Send State", "gpu0"),
                    _comm("Prefix-Scan P2P", "O(h·d_k²) — indep. of T!", "right"),
                    _gpu(1, "GPU 1", [_mat("S_3 = γ²S_c0 + S_loc1", S_3)], "State Updated", "gpu1"),
                ],
            },
            {
                "title": "CP Step 3: Exact Chunk Outputs After State Carry",
                "text": "GPU 1 adds the decayed carry-state γ^(Δt)·S_chunk0 into its local queries, yielding the exact sequential DeltaNet output O_1.",
                "rationale": "Mathematically identical to running the RNN sequentially across all T tokens, while parallelizing compute across CP GPUs with tiny O(d_k^2) communication.",
                "formula": "$$o_t = q_t (\\gamma^{t-t_0} S_{\\text{chunk},0} + S_{\\text{loc},t})$$",
                "metrics": _metrics([O0, O1], 4 * d_k * d_k, [S_3], 0,
                                    "O(\\frac{T}{CP} d_k)", "O(\\frac{h}{CP} T d_k^2)", "O(h \\cdot d_k^2)", "O(0)", "None"),
                "elements": [
                    _gpu(0, "GPU 0 (Exact t0–t1)", [_mat("O0", O0)], "Exact Output", "gpu0"),
                    _gpu(1, "GPU 1 (Exact t2–t3)", [_mat("O1", O1)], "Exact Output", "gpu1"),
                ],
            },
            {
                "title": "CP Hardware Footprint Summary (Per GPU)",
                "text": "Per-GPU scaling bounds for DeltaNet under Context Parallelism (CP).",
                "rationale": "Prefix-scan CP requires only O(h·d_k^2) state transfer—completely independent of sequence length T!",
                "formula": "$$\\text{Per-GPU CP Scaling (DeltaNet Prefix Scan)}$$",
                "metrics": _summary_metrics(
                    "O(h \\cdot d_k^2)",
                    "O(\\frac{h}{CP} T d_k^2)",
                    "O(h \\cdot d_k^2)",
                    "O(h \\cdot d_k^2)",
                    "Prefix Scan",
                ),
                "elements": [],
            },
        ]

    # ---- Ring Attention CP (Bidirectional / Causal / MHA / MQA / GQA / Flash) ----
    Q, K, V = np.round(X @ W_Q, 2), np.round(X @ W_K, 2), np.round(X @ W_V, 2)

    if p["causal"]:
        # Zig-Zag / Striped token assignment for load balance: GPU 0 gets [0, 3], GPU 1 gets [1, 2]
        idx0, idx1 = [0, 3], [1, 2]
        tok0 = [[f"t0: {words[0]}"], [f"t3: {words[3]}"]]
        tok1 = [[f"t1: {words[1]}"], [f"t2: {words[2]}"]]
        split_title = "CP Step 1: Zig-Zag (Striped) Sequence Split for Causal Balance"
        split_text = "Naive contiguous split ([t0,t1] vs [t2,t3]) leaves GPU 0 idle (3 masked cells vs 7!). Zig-Zag CP assigns [t0, t3] to GPU 0 and [t1, t2] to GPU 1 → exact 50/50 causal compute balance!"
        split_rat = "Used in Megatron-Core CP & Striped Ring Attention: pairing early tokens with late tokens equalizes the lower-triangular workload across every GPU."
        banner_el = _banner("Causal CP Trick: Zig-Zag assignment [t0,t3] & [t1,t2] gives 5 active cells on GPU 0 and 5 on GPU 1!", "good")
    else:
        idx0, idx1 = [0, 1], [2, 3]
        tok0 = [[f"t0: {words[0]}"], [f"t1: {words[1]}"]]
        tok1 = [[f"t2: {words[2]}"], [f"t3: {words[3]}"]]
        split_title = f"CP Step 1: Sequence-Axis Sharding ({name})"
        split_text = "The sequence of T=4 tokens is split along the sequence dimension: GPU 0 owns ['The', 'cat'] and GPU 1 owns ['sat', 'mat']. All weights W_Q, W_K, W_V are replicated."
        split_rat = "Context Parallelism cuts activation memory and KV cache per GPU by 1/CP, enabling million-token context windows that cannot fit on a single GPU."
        banner_el = _banner(
            "Ring-FlashAttention: Inter-GPU Ring P2P of (K, V) overlaps directly with SRAM-tiled FlashAttention!"
            if p["flash"]
            else "Ring Attention (or DeepSpeed Ulysses All-to-All): Shards sequence length T across CP GPUs.",
            "info",
        )

    Q0, K0, V0 = Q[idx0], K[idx0], V[idx0]
    Q1, K1, V1 = Q[idx1], K[idx1], V[idx1]

    def _causal_mask_pair(q_idx: list[int], k_idx: list[int]) -> np.ndarray:
        return np.array([[1 if qi >= kj else 0 for kj in k_idx] for qi in q_idx])

    # Round 1: Local Q_r x K_r^T
    S0_r1 = np.round((Q0 @ K0.T) / np.sqrt(d_k), 2)
    S1_r1 = np.round((Q1 @ K1.T) / np.sqrt(d_k), 2)
    if p["causal"]:
        m0_r1 = _causal_mask_pair(idx0, idx0)
        m1_r1 = _causal_mask_pair(idx1, idx1)
        S0_r1_m = np.where(m0_r1 == 1, S0_r1, -1e9)
        S1_r1_m = np.where(m1_r1 == 1, S1_r1, -1e9)
    else:
        S0_r1_m, S1_r1_m = S0_r1, S1_r1

    max0_1 = np.max(S0_r1_m, axis=1, keepdims=True)
    exp0_1 = np.exp(S0_r1_m - max0_1)
    l0_1 = np.sum(exp0_1, axis=1, keepdims=True)
    O0_1 = exp0_1 @ V0

    max1_1 = np.max(S1_r1_m, axis=1, keepdims=True)
    exp1_1 = np.exp(S1_r1_m - max1_1)
    l1_1 = np.sum(exp1_1, axis=1, keepdims=True)
    O1_1 = exp1_1 @ V1

    # Round 2: Remote K_{1-r}, V_{1-r} received via Ring P2P!
    S0_r2 = np.round((Q0 @ K1.T) / np.sqrt(d_k), 2)
    S1_r2 = np.round((Q1 @ K0.T) / np.sqrt(d_k), 2)
    if p["causal"]:
        m0_r2 = _causal_mask_pair(idx0, idx1)
        m1_r2 = _causal_mask_pair(idx1, idx0)
        S0_r2_m = np.where(m0_r2 == 1, S0_r2, -1e9)
        S1_r2_m = np.where(m1_r2 == 1, S1_r2, -1e9)
    else:
        S0_r2_m, S1_r2_m = S0_r2, S1_r2

    max0_new = np.maximum(max0_1, np.max(S0_r2_m, axis=1, keepdims=True))
    exp0_2 = np.exp(S0_r2_m - max0_new)
    l0_new = np.exp(max0_1 - max0_new) * l0_1 + np.sum(exp0_2, axis=1, keepdims=True)
    O0_final = np.round((np.exp(max0_1 - max0_new) * O0_1 + exp0_2 @ V1) / l0_new, 2)

    max1_new = np.maximum(max1_1, np.max(S1_r2_m, axis=1, keepdims=True))
    exp1_2 = np.exp(S1_r2_m - max1_new)
    l1_new = np.exp(max1_1 - max1_new) * l1_1 + np.sum(exp1_2, axis=1, keepdims=True)
    O1_final = np.round((np.exp(max1_1 - max1_new) * O1_1 + exp1_2 @ V0) / l1_new, 2)

    kv_label = "2h_{kv}" if variant == "grouped_query" else ("2" if variant == "multi_query" else "2h")
    kv_eq_cp = f"O(\\frac{{{kv_label}}}{{CP}} T d_k)"
    comm_eq_cp = f"O({kv_label} \\cdot T d_k)"
    mem_eq_cp = "O(B_r \\cdot d)" if p["flash"] else "O(\\frac{h}{CP^2} T^2)"

    return [
        {
            "title": split_title,
            "text": split_text,
            "rationale": split_rat,
            "formula": "$$Q_r = X_r W_Q,\\; K_r = X_r W_K,\\; V_r = X_r W_V \\quad (T_r = T / CP)$$",
            "metrics": _metrics([Q0, K0, V0], 3 * 2 * 2 * d * d_k, [K0, V0], 0,
                                "O(\\frac{h}{CP} T d_k)", "O(\\frac{h}{CP} T d d_k)", kv_eq_cp, "O(0)", "None"),
            "elements": [
                banner_el,
                _gpu(0, "GPU 0 (Seq Shard 0)", [_mat("Tokens", tok0), _mat("Q0", Q0), _mat("K0", K0)], "T/CP Tokens", "gpu0"),
                _gpu(1, "GPU 1 (Seq Shard 1)", [_mat("Tokens", tok1), _mat("Q1", Q1), _mat("K1", K1)], "T/CP Tokens", "gpu1"),
            ],
        },
        {
            "title": "CP Step 2: Ring Round 1 — Local Block + Async P2P Send (K, V)",
            "text": "Each GPU computes local block attention (Q_r × K_r^T) and tracks running online-softmax stats (m_r, l_r), WHILE asynchronously sending its (K_r, V_r) shard to the next GPU in the ring.",
            "rationale": "Overlapping P2P communication with local attention compute hides network latency almost completely when sequence chunks T/CP are large!",
            "formula": "$$S_{r,loc} = Q_r K_r^T / \\sqrt{d_k},\\quad \\text{Async P2P}: (K_r, V_r) \\to \\text{GPU } (r+1)\\!\\bmod\\! CP$$",
            "metrics": _metrics([S0_r1, max0_1, l0_1], 4 * 2 * 2 * d_k, [K0, V0], K0.size + V0.size,
                                mem_eq_cp, "O(\\frac{h}{CP^2} T^2 d_k)", kv_eq_cp, comm_eq_cp, "Ring P2P (Async)"),
            "elements": [
                _gpu(0, "GPU 0 (Round 1)", [_mat("S0_loc", S0_r1), _mat("m0", np.round(max0_1, 2)), _mat("l0", np.round(l0_1, 2))], "Local Block", "gpu0"),
                _comm("Ring P2P (K, V)", f"Send/Recv {kv_label}·(T/CP)·d_k", "bi"),
                _gpu(1, "GPU 1 (Round 1)", [_mat("S1_loc", S1_r1), _mat("m1", np.round(max1_1, 2)), _mat("l1", np.round(l1_1, 2))], "Local Block", "gpu1"),
            ],
        },
        {
            "title": "CP Step 3: Ring Round 2 — Remote KV & Online Softmax Rescale",
            "text": "After receiving the remote (K, V) block, each GPU scores its local Q_r against remote K and algebraically rescales its running (m, l, O) to reconstruct the EXACT global attention output!",
            "rationale": "Just like FlashAttention's inner loop, online softmax ensures Ring Attention is bit-for-bit mathematically equivalent to full single-GPU attention—with zero All-Reduce after W_O!",
            "formula": "$$O_r = \\frac{e^{m_{old}-m_{new}} O_{old} + e^{S_{rem}-m_{new}} V_{rem}}{l_{new}}$$",
            "metrics": _metrics([O0_final, l0_new], 4 * 2 * 2 * d_k, [K0, V0], 0,
                                "O(\\frac{T}{CP} d_k)", "O(\\frac{h}{CP^2} T^2 d_k)", kv_eq_cp, "O(0)", "None"),
            "elements": [
                _gpu(0, "GPU 0 (Exact Shard 0)", [_mat("S0_rem", S0_r2), _op("→"), _mat("Exact O0", O0_final)], "Rescaled Exact", "gpu0"),
                _gpu(1, "GPU 1 (Exact Shard 1)", [_mat("S1_rem", S1_r2), _op("→"), _mat("Exact O1", O1_final)], "Rescaled Exact", "gpu1"),
            ],
        },
        {
            "title": "CP Hardware Footprint Summary (Per GPU)",
            "text": f"Per-GPU scaling bounds for {name} under Context Parallelism (CP).",
            "rationale": "Shards sequence activations, compute, and KV cache by 1/CP (and note: GQA/MQA send fewer KV heads around the ring than MHA!).",
            "formula": "$$\\text{Per-GPU CP Scaling } (CP = P)$$",
            "metrics": _summary_metrics(
                mem_eq_cp,
                "O(\\frac{h}{CP} T^2 d_k)",
                kv_eq_cp,
                comm_eq_cp,
                "Ring P2P (Overlapped)",
            ),
            "elements": [],
        },
    ]


# ---------------------------------------------------------------------------
# 3. KV-CACHE CONTEXT PARALLELISM (KVCP = 2: Decode Split-KV / Helix)
# ---------------------------------------------------------------------------

def _generate_kvcp_steps(variant: str, p: dict) -> list[dict]:
    rng = np.random.RandomState(42)
    T, d, d_k = 4, 4, 2
    name = p["name"]

    # ---- DeltaNet: Constant-Size State → KVCP N/A! ----
    if p["delta"]:
        X = np.round(rng.randn(2, d), 1)
        W_Q, W_K, W_V = [np.round(rng.randn(d, d_k), 1) for _ in range(3)]
        Q, K, V = np.round(X @ W_Q, 2), np.round(X @ W_K, 2), np.round(X @ W_V, 2)
        S = np.round(0.9 * (K[0:1].T @ V[0:1]) + K[1:2].T @ V[1:2], 2)
        q_new = np.round(rng.randn(1, d_k), 2)
        o_new = np.round(q_new @ S, 2)

        return [
            {
                "title": "KVCP Step 1: Why DeltaNet Does NOT Need KVCP!",
                "text": "KVCP shards a growing O(T) KV cache along the sequence length T during long-context decode. DeltaNet compresses ALL past tokens into a fixed d_k × d_k recurrent state S—there is NO growing KV cache!",
                "rationale": "Even at T = 10,000,000 tokens, DeltaNet's state stays O(h · d_k^2) per layer. If state memory ever needs multi-GPU distribution, shard by heads (TP) or layers (PP)—never by sequence length T.",
                "formula": "$$\\text{Memory}(T) = O(h \\cdot d_k^2) \\quad \\text{(Constant in } T \\Rightarrow \\text{KVCP N/A)}$$",
                "metrics": _metrics([S, q_new, o_new], d_k * d_k, [S], 0,
                                    "O(h \\cdot d_k^2)", "O(h \\cdot d_k^2)", "O(h \\cdot d_k^2)", "O(0)", "N/A"),
                "elements": [
                    _banner("Architectural Advantage: DeltaNet has O(1) state in sequence length T → KVCP is unnecessary!", "good"),
                    _gpu(0, "Single GPU (Any Sequence Length T)", [_mat("q_t (1×2)", q_new), _op("×"), _mat("Fixed State S (2×2)", S), _op("="), _mat("o_t", o_new)], "O(1) State!", "gpu0"),
                ],
            },
            {
                "title": "KVCP Hardware Footprint Summary (DeltaNet)",
                "text": "DeltaNet eliminates the O(T) KV-cache decode bottleneck architecturally.",
                "rationale": "Use TP (head sharding) or PP (layer sharding) instead of KVCP for linear/recurrent attention models.",
                "formula": "$$\\text{KVCP Status: Not Applicable (O(1) State)}$$",
                "metrics": _summary_metrics("O(h d_k^2)", "O(h d_k^2)", "O(h d_k^2)", "O(0)", "N/A (Use TP/PP)"),
                "elements": [],
            },
        ]

    # ---- Compute Exact KVCP Decode Math for Softmax Attentions ----
    if p["cross"]:
        cached_toks_0 = [["Le"], ["chat"]]
        cached_toks_1 = [["est"], ["là"]]
        q_label = "q_dec (new token)"
        kv_desc = "Encoder KV Cache"
        T_sym = "T_{enc}"
    else:
        cached_toks_0 = [["The"], ["cat"]]
        cached_toks_1 = [["sat"], ["mat"]]
        q_label = "q_t (decode token)"
        kv_desc = "KV Cache"
        T_sym = "T"

    X_hist = np.round(rng.randn(T, d), 1)
    W_Q, W_K, W_V = [np.round(rng.randn(d, d_k), 1) for _ in range(3)]
    q_t = np.round(rng.randn(1, d_k), 2)

    if p["mla"]:
        d_c = 2
        W_DKV = np.round(rng.randn(d, d_c), 1)
        W_UK = np.round(rng.randn(d_c, d_k), 1)
        W_UV = np.round(rng.randn(d_c, d_k), 1)
        C_all = np.round(X_hist @ W_DKV, 2)
        C0, C1 = C_all[0:2], C_all[2:4]
        K0, V0 = np.round(C0 @ W_UK, 2), np.round(C0 @ W_UV, 2)
        K1, V1 = np.round(C1 @ W_UK, 2), np.round(C1 @ W_UV, 2)
        kv_eq_per_gpu = "O(\\frac{T}{KVCP} d_c)"
        kv0_mats = [_mat("c_KV Shard 0", C0)]
        kv1_mats = [_mat("c_KV Shard 1", C1)]
        kv_arrays_0 = [C0]
        kv_banner = _banner("MLA + KVCP (Helix): Shards the tiny latent cache c_KV along T—zero K,V replication and tiny O(h·d_k) LSE reduce!", "good")
    else:
        K_all = np.round(X_hist @ W_K, 2)
        V_all = np.round(X_hist @ W_V, 2)
        K0, V0 = K_all[0:2], V_all[0:2]
        K1, V1 = K_all[2:4], V_all[2:4]
        kv_heads = "2h_{kv}" if variant == "grouped_query" else ("2" if variant == "multi_query" else "2h")
        kv_eq_per_gpu = f"O(\\frac{{{kv_heads}}}{{KVCP}} {T_sym} d_k)"
        kv0_mats = [_mat("K Shard 0", K0), _mat("V Shard 0", V0)]
        kv1_mats = [_mat("K Shard 1", K1), _mat("V Shard 1", V1)]
        kv_arrays_0 = [K0, V0]
        if variant in ("multi_query", "grouped_query"):
            kv_banner = _banner(f"{p['short']} + KVCP Superpower: Unlike TP (which duplicates KV when TP > h_kv), KVCP shards {T_sym} across GPUs with ZERO KV duplication!", "good")
        elif p["flash"]:
            kv_banner = _banner("FlashDecoding / Split-KV: Uses FlashAttention's online-softmax (m, l) across GPUs to unlock KVCP × HBM bandwidth at batch=1!", "good")
        elif p["windowed"]:
            kv_banner = _banner("Windowed + KVCP: Only ranks holding the latest W tokens participate; older KV shards are skipped/evicted!", "info")
        else:
            kv_banner = _banner("KVCP (Decode Context Parallelism / Helix): Never moves the huge KV cache—only broadcasts tiny q_t and reduces (O_r, m_r, l_r)!", "info")

    # Local partial attention on each GPU
    S0 = np.round((q_t @ K0.T) / np.sqrt(d_k), 2)
    S1 = np.round((q_t @ K1.T) / np.sqrt(d_k), 2)

    m0 = np.max(S0, axis=1, keepdims=True)
    e0 = np.exp(S0 - m0)
    l0 = np.sum(e0, axis=1, keepdims=True)
    O0 = np.round((e0 / l0) @ V0, 3)

    m1 = np.max(S1, axis=1, keepdims=True)
    e1 = np.exp(S1 - m1)
    l1 = np.sum(e1, axis=1, keepdims=True)
    O1 = np.round((e1 / l1) @ V1, 3)

    # Exact global LSE online-softmax merge!
    if p["windowed"]:
        # Window covers only most recent 2 tokens (Shard 1 on GPU 1!)
        O_exact = np.round(O1, 3)
        step3_text = "Because the sliding window W=2 only covers the most recent 2 tokens (stored on GPU 1), GPU 0's older KV shard is completely skipped! Final decode output is simply O_1."
        step3_formula = "$$O_{\\text{global}} = O_1 \\quad (\\text{Older Shard 0 outside window } W)$$"
        comm_val_merge = 0
        comm_eq_merge = "O(0)\\text{ or }O(h d_k)"
        comm_name_merge = "Window Skip / LSE"
        step3_elements = [
            _gpu(0, "GPU 0 (Old Shard)", [_mat("Skipped (Age > W)", [["—", "—"]])], "Evicted / Idle", "neutral"),
            _comm("Window Routing", "Only active W ranks reduce", "right"),
            _gpu(1, "GPU 1 (Recent W)", [_mat("O1 (Active)", O1)], "Active Window", "gpu1"),
            _op("="),
            _mat("Exact O_t", O_exact),
        ]
    else:
        m_glob = np.maximum(m0, m1)
        w0 = np.exp(m0 - m_glob) * l0
        w1 = np.exp(m1 - m_glob) * l1
        l_glob = w0 + w1
        O_exact = np.round((w0 * O0 + w1 * O1) / l_glob, 3)
        step3_text = "Instead of moving the gigabyte KV cache, each GPU sends ONLY its tiny partial output O_r plus 2 scalars (m_r, l_r) to an Online-Softmax LSE Reduce—reconstructing the EXACT global decode output!"
        step3_formula = "$$m = \\max(m_0, m_1),\\; O = \\frac{e^{m_0-m} l_0 O_0 + e^{m_1-m} l_1 O_1}{e^{m_0-m} l_0 + e^{m_1-m} l_1}$$"
        comm_val_merge = O0.size + 2
        comm_eq_merge = "O(h \\cdot d_k)"
        comm_name_merge = "LSE All-Reduce"
        step3_elements = [
            _gpu(0, "GPU 0", [_mat("O0", O0), _mat("m0, l0", np.round(np.hstack([m0, l0]), 2))], "Send O(h·d_k)", "gpu0"),
            _comm("LSE Merge (All-Reduce)", "Only (O_r, m_r, l_r) — O(h·d_k)!", "bi"),
            _gpu(1, "GPU 1", [_mat("O1", O1), _mat("m1, l1", np.round(np.hstack([m1, l1]), 2))], "Send O(h·d_k)", "gpu1"),
            _op("="),
            _mat("Exact O_t", O_exact),
        ]

    return [
        {
            "title": f"KVCP Step 1: Sequence-Sharded {kv_desc} + Broadcast Query ({name})",
            "text": f"During long-context decoding, the {kv_desc} is partitioned along sequence length across KVCP=2 GPUs ({T_sym}/KVCP tokens per GPU). The single new decode query q_t is Broadcast to both GPUs.",
            "rationale": "Decode is severely HBM-bandwidth bound! Sharding KV across KVCP GPUs multiplies aggregate HBM bandwidth by KVCP× and fits million-token caches in memory.",
            "formula": f"$$\\text{{KV}}_r = \\text{{KV}}_{{r\\cdot {T_sym}/KVCP : (r+1){T_sym}/KVCP}},\\quad \\text{{Broadcast}}(q_t)$$",
            "metrics": _metrics([q_t] + kv_arrays_0, 0, kv_arrays_0, q_t.size,
                                kv_eq_per_gpu, "O(0)", kv_eq_per_gpu, "O(h \\cdot d_k)", "Broadcast q_t"),
            "elements": [
                kv_banner,
                _gpu(0, "GPU 0 (KV Shard 0)", [_mat("Cached", cached_toks_0)] + kv0_mats, f"{T_sym}/KVCP", "gpu0"),
                _comm("Broadcast q_t", "Tiny: 1 token O(h·d_k)", "bi"),
                _gpu(1, "GPU 1 (KV Shard 1)", [_mat("Cached", cached_toks_1)] + kv1_mats, f"{T_sym}/KVCP", "gpu1"),
            ],
        },
        {
            "title": "KVCP Step 2: Parallel Local Partial Attention (O_r, m_r, l_r)",
            "text": "Each GPU attends the broadcast query q_t against ONLY its local KV shard—streaming local HBM at full speed and outputting partial context O_r, local max m_r, and local normalizer l_r.",
            "rationale": "Zero KV cache tokens ever cross the network! Each GPU does strictly 1/KVCP of the decode memory reads and FLOPs.",
            "formula": "$$S_r = \\frac{q_t K_r^T}{\\sqrt{d_k}},\\; m_r = \\max(S_r),\\; l_r = \\sum e^{S_r - m_r},\\; O_r = \\frac{e^{S_r - m_r}}{l_r} V_r$$",
            "metrics": _metrics([S0, O0, m0, l0], 4 * 2 * d_k, kv_arrays_0, 0,
                                "O(\\frac{T}{KVCP})", f"O(\\frac{{h}}{{KVCP}} {T_sym} d_k)", kv_eq_per_gpu, "O(0)", "None"),
            "elements": [
                _gpu(0, "GPU 0 (Local Decode)", [_mat(q_label, q_t), _op("→"), _mat("S0", S0), _mat("O0", O0)], f"m0={m0[0,0]:.2f}, l0={l0[0,0]:.2f}", "gpu0"),
                _gpu(1, "GPU 1 (Local Decode)", [_mat(q_label, q_t), _op("→"), _mat("S1", S1), _mat("O1", O1)], f"m1={m1[0,0]:.2f}, l1={l1[0,0]:.2f}", "gpu1"),
            ],
        },
        {
            "title": "KVCP Step 3: Online-Softmax LSE Reduction (Exact Merge)",
            "text": step3_text,
            "rationale": "Because communication is only O(h·d_k) per decode token (independent of context length T!), KVCP achieves near-linear decode speedup on 128K–1M+ contexts.",
            "formula": step3_formula,
            "metrics": _metrics([O_exact], 6 * d_k, kv_arrays_0, comm_val_merge,
                                "O(h \\cdot d_k)", "O(h \\cdot d_k)", kv_eq_per_gpu, comm_eq_merge, comm_name_merge),
            "elements": step3_elements,
        },
        {
            "title": "KVCP Hardware Footprint Summary (Per GPU, Decode)",
            "text": f"Per-GPU decode scaling bounds for {name} under KV-Cache Context Parallelism (KVCP).",
            "rationale": "Multiplies decode HBM bandwidth by KVCP×, cuts per-GPU KV cache by 1/KVCP (even for MQA/GQA/MLA!), and only communicates O(h·d_k) per token.",
            "formula": "$$\\text{Per-GPU KVCP Scaling (Decode)}$$",
            "metrics": _summary_metrics(
                kv_eq_per_gpu,
                f"O(\\frac{{h}}{{KVCP}} {T_sym} d_k)",
                kv_eq_per_gpu,
                "O(h \\cdot d_k)",
                "Bcast q + LSE Reduce",
            ),
            "elements": [],
        },
    ]


# ---------------------------------------------------------------------------
# 4. PIPELINE PARALLELISM (PP = 2)
# ---------------------------------------------------------------------------

def _generate_pp_steps(variant: str, p: dict) -> list[dict]:
    rng = np.random.RandomState(42)
    T, d, d_k = 3, 4, 2
    name = p["name"]
    words = [["The"], ["cat"], ["sat"]]
    X_in = np.round(rng.randn(T, d), 1)

    # Stage 0 layer attention (Layers 1..L/2)
    W_Q0, W_K0, W_V0, W_O0 = [np.round(rng.randn(d if i < 3 else d_k, d_k if i < 3 else d), 1) for i in range(4)]
    Q0, K0, V0 = np.round(X_in @ W_Q0, 2), np.round(X_in @ W_K0, 2), np.round(X_in @ W_V0, 2)
    if p["delta"]:
        S0 = np.round(0.9 * (K0[0:1].T @ V0[0:1]) + K0[1:2].T @ V0[1:2], 2)
        O0 = np.round(Q0 @ S0, 2)
    else:
        S0_mat = (Q0 @ K0.T) / np.sqrt(d_k)
        if p["causal"]:
            S0_mat = np.where(np.tril(np.ones((T, T))) == 1, S0_mat, -1e9)
        elif p["windowed"]:
            S0_mat = np.where((np.eye(T) + np.eye(T, k=1) + np.eye(T, k=-1)) == 1, S0_mat, -1e9)
        O0 = np.round(_softmax(S0_mat) @ V0, 2)
    Y_stage0 = np.round(X_in + 0.5 * (O0 @ W_O0), 2)  # Residual stream output of Stage 0

    # Stage 1 layer attention (Layers L/2+1..L) taking Y_stage0 as input!
    W_Q1, W_K1, W_V1, W_O1 = [np.round(rng.randn(d if i < 3 else d_k, d_k if i < 3 else d), 1) for i in range(4)]
    Q1, K1, V1 = np.round(Y_stage0 @ W_Q1, 2), np.round(Y_stage0 @ W_K1, 2), np.round(Y_stage0 @ W_V1, 2)
    if p["delta"]:
        S1 = np.round(0.9 * (K1[0:1].T @ V1[0:1]) + K1[1:2].T @ V1[1:2], 2)
        O1 = np.round(Q1 @ S1, 2)
    else:
        S1_mat = (Q1 @ K1.T) / np.sqrt(d_k)
        if p["causal"]:
            S1_mat = np.where(np.tril(np.ones((T, T))) == 1, S1_mat, -1e9)
        elif p["windowed"]:
            S1_mat = np.where((np.eye(T) + np.eye(T, k=1) + np.eye(T, k=-1)) == 1, S1_mat, -1e9)
        O1 = np.round(_softmax(S1_mat) @ V1, 2)
    Y_stage1 = np.round(Y_stage0 + 0.5 * (O1 @ W_O1), 2)

    kv_layer = p["kv_eq_single"].replace("O(", "").rstrip(")")
    kv_eq_pp = f"O(\\frac{{L}}{{PP}} \\cdot {kv_layer})"
    flops_layer = p["flops_eq_single"].replace("O(", "").rstrip(")")
    flops_eq_pp = f"O(\\frac{{L}}{{PP}} \\cdot {flops_layer})"

    cross_note = (
        "For Cross Attention, Encoder stages compute and forward final Encoder representations (or K_enc, V_enc) to Decoder pipeline stages."
        if p["cross"]
        else f"Inside Stage 0, every {p['short']} layer runs completely unsharded—zero intra-layer communication!"
    )

    return [
        {
            "title": f"PP Step 1: Vertical Layer Partitioning ({name})",
            "text": f"Pipeline Parallelism slices the L Transformer layers across PP=2 GPUs: GPU 0 holds Layers 1..L/2 (Stage 0) and GPU 1 holds Layers L/2+1..L (Stage 1). {cross_note}",
            "rationale": "Each GPU stores only 1/PP of the model weights AND 1/PP of the total multi-layer KV cache (or latent c_KV / recurrent state S), using minimal inter-node bandwidth.",
            "formula": "$$\\text{Stage } 0: \\mathcal{L}_{1 \\dots L/2},\\quad \\text{Stage } 1: \\mathcal{L}_{L/2+1 \\dots L}$$",
            "metrics": _metrics([X_in], 0, [], 0, "O(T \\cdot d)", "O(0)", kv_eq_pp, "O(0)", "None"),
            "elements": [
                _gpu(0, "GPU 0 — Stage 0 (Layers 1..L/2)", [_mat("Tokens", words), _mat("X^(0)", X_in)], "L/PP Layers", "gpu0"),
                _op("⋯"),
                _gpu(1, "GPU 1 — Stage 1 (Layers L/2+1..L)", [_mat("Waiting for Y^(0)", [["⏳", "⏳"], ["⏳", "⏳"], ["⏳", "⏳"]])], "L/PP Layers", "gpu1"),
            ],
        },
        {
            "title": "PP Step 2: Stage 0 Local Attention → P2P Send Residual Y",
            "text": f"GPU 0 runs full unsharded {name} through Layers 1..L/2, then sends ONLY the residual activation tensor Y^(0) (shape T×d) via point-to-point Send/Recv to GPU 1.",
            "rationale": "Notice how tiny PP communication is compared to TP: just ONE P2P send of O(T·d) every L/PP layers (works great even over Ethernet/InfiniBand across nodes!).",
            "formula": "$$Y^{(0)} = \\text{Stage}_0(X^{(0)}) \\xrightarrow{\\text{P2P Send}} X^{(1)}$$",
            "metrics": _metrics([O0, Y_stage0], 4 * T * T * d_k, [K0, V0], Y_stage0.size,
                                p["mem_eq_single"], flops_eq_pp, kv_eq_pp, "O(T \\cdot d)", "P2P Send/Recv"),
            "elements": [
                _gpu(0, "GPU 0 — Stage 0", [_mat("Attn O^(0)", O0), _op("→"), _mat("Y^(0) (3×4)", Y_stage0)], "Local Layers", "gpu0"),
                _comm("P2P Send / Recv", "1× per L/PP layers: O(T·d)", "right"),
                _gpu(1, "GPU 1 — Stage 1", [_mat("X^(1) = Y^(0)", Y_stage0), _op("→"), _mat("Y^(1)", Y_stage1)], "Continues Forward", "gpu1"),
            ],
        },
        {
            "title": "PP Step 3: 1F1B Micro-Batch Schedule & Pipeline Bubble",
            "text": "To keep both GPUs busy instead of sitting idle waiting for one batch, PP splits each batch into M micro-batches (m0..m3) using 1F1B (One-Forward-One-Backward) scheduling.",
            "rationale": "The pipeline bubble fraction is (PP-1)/(M + PP - 1). Increasing micro-batches M (or using Interleaved PP / DualPipe) shrinks the idle bubble dramatically.",
            "formula": "$$\\text{Bubble Fraction} = \\frac{PP - 1}{M + PP - 1} \\xrightarrow{M \\gg PP} 0$$",
            "metrics": _metrics([Y_stage0, Y_stage1], 4 * T * T * d_k, [K0, V0], Y_stage0.size,
                                "O(PP \\cdot T \\cdot d)", flops_eq_pp, kv_eq_pp, "O(T \\cdot d)", "1F1B P2P"),
            "elements": [
                _pipeline_diagram(
                    [
                        {
                            "label": "GPU 0 (Stage 0)",
                            "rank": 0,
                            "slots": [
                                {"type": "fwd", "text": "F0"},
                                {"type": "fwd", "text": "F1"},
                                {"type": "fwd", "text": "F2"},
                                {"type": "bwd", "text": "B0"},
                                {"type": "fwd", "text": "F3"},
                                {"type": "bwd", "text": "B1"},
                                {"type": "bwd", "text": "B2"},
                                {"type": "bwd", "text": "B3"},
                            ],
                        },
                        {
                            "label": "GPU 1 (Stage 1)",
                            "rank": 1,
                            "slots": [
                                {"type": "bubble", "text": "idle"},
                                {"type": "fwd", "text": "F0"},
                                {"type": "bwd", "text": "B0"},
                                {"type": "fwd", "text": "F1"},
                                {"type": "bwd", "text": "B1"},
                                {"type": "fwd", "text": "F2"},
                                {"type": "bwd", "text": "B2"},
                                {"type": "fwd", "text": "F3"},
                            ],
                        },
                    ],
                    "1F1B Schedule (PP=2, M=4 micro-batches) — Bubble = (2-1)/(4+2-1) = 20%",
                ),
            ],
        },
        {
            "title": "PP Hardware Footprint Summary (Per GPU)",
            "text": f"Per-GPU multi-layer scaling bounds for {name} under Pipeline Parallelism (PP).",
            "rationale": "Lowest communication volume of all model-parallel strategies—ideal across nodes—with the tradeoff of pipeline bubbles and micro-batch activation buffering.",
            "formula": "$$\\text{Per-GPU PP Scaling } (PP = P)$$",
            "metrics": _summary_metrics(
                p["mem_eq_single"],
                flops_eq_pp,
                kv_eq_pp,
                "O(T \\cdot d) / \\text{stage}",
                "P2P Send/Recv",
            ),
            "elements": [],
        },
    ]


# ---------------------------------------------------------------------------
# 5. EXPERT PARALLELISM + ATTENTION (EP = 2: DP-Attention + MoE All-to-All)
# ---------------------------------------------------------------------------

def _generate_ep_steps(variant: str, p: dict) -> list[dict]:
    rng = np.random.RandomState(42)
    T, d, d_k = 2, 4, 2
    name = p["name"]

    # Two independent batch sequences across EP ranks (DP-Attention!)
    toks_a = [["The"], ["cat"]]
    toks_b = [["A"], ["dog"]]
    X_a = np.round(rng.randn(T, d), 1)
    X_b = np.round(rng.randn(T, d), 1)

    W_Q, W_K, W_V, W_O = [np.round(rng.randn(d if i < 3 else d_k, d_k if i < 3 else d), 1) for i in range(4)]

    def _run_attn(X: np.ndarray) -> np.ndarray:
        Q, K, V = X @ W_Q, X @ W_K, X @ W_V
        if p["delta"]:
            S = 0.9 * (K[0:1].T @ V[0:1]) + K[1:2].T @ V[1:2]
            O = Q @ S
        else:
            S = (Q @ K.T) / np.sqrt(d_k)
            if p["causal"]:
                S = np.where(np.tril(np.ones((T, T))) == 1, S, -1e9)
            O = _softmax(S) @ V
        return np.round(O @ W_O, 2)

    Y_a = _run_attn(X_a)
    Y_b = _run_attn(X_b)

    # Router gate: 2 experts (Expert 0 on GPU 0, Expert 1 on GPU 1)
    # Deterministic routing so 1 token stays local and 1 crosses GPUs!
    # GPU 0 tokens: "The" -> E0 (local), "cat" -> E1 (send to GPU 1)
    # GPU 1 tokens: "A" -> E0 (send to GPU 0), "dog" -> E1 (local)
    gate_a = np.array([[0.82, 0.18], [0.21, 0.79]])
    gate_b = np.array([[0.76, 0.24], [0.15, 0.85]])

    # Dispatched token batches at each Expert GPU
    E0_in = np.vstack([Y_a[0:1], Y_b[0:1]])  # "The" (from GPU 0) + "A" (from GPU 1)
    E1_in = np.vstack([Y_a[1:2], Y_b[1:2]])  # "cat" (from GPU 0) + "dog" (from GPU 1)

    W_E0 = np.round(rng.randn(d, d), 1)
    W_E1 = np.round(rng.randn(d, d), 1)
    E0_out = np.round(np.maximum(0, E0_in @ W_E0), 2)
    E1_out = np.round(np.maximum(0, E1_in @ W_E1), 2)

    # Combined back to original DP-Attention ranks
    Out_a = np.vstack([E0_out[0:1], E1_out[0:1]])
    Out_b = np.vstack([E0_out[1:2], E1_out[1:2]])

    mla_banner = (
        _banner("DeepSeek-V2/V3 Architecture: MLA runs in DP-Attention across EP ranks (zero c_KV duplication!) paired with All-to-All EP-MoE!", "good")
        if p["mla"]
        else _banner(f"Production MoE Pattern: {p['short']} runs in DP-Attention (local KV per rank), while FFN Experts shard via EP + All-to-All!", "info")
    )

    return [
        {
            "title": f"EP Step 1: DP-Attention Before MoE ({name})",
            "text": f"Expert Parallelism (EP) shards FFN Experts across GPUs—NOT standard attention! Instead, {name} runs in DP-Attention mode: GPU 0 processes Seq A ('The, cat') and GPU 1 processes Seq B ('A, dog') with completely local KV caches.",
            "rationale": "Running Attention in DP mode across EP ranks avoids duplicating KV caches (crucial for MLA/GQA/MQA!) and eliminates attention communication—all collective bandwidth is saved for MoE All-to-All.",
            "formula": "$$Y_r = \\text{Attn}(X_r) \\quad (\\text{Independent batch per EP rank; zero Attn comm})$$",
            "metrics": _metrics([Y_a], 4 * T * T * d_k, [], 0,
                                p["mem_eq_single"], p["flops_eq_single"], p["kv_eq_single"], "O(0)", "None (DP-Attn)"),
            "elements": [
                mla_banner,
                _gpu(0, "GPU 0 (DP-Attn Seq A)", [_mat("Seq A", toks_a), _op("→"), _mat("Y_A (2×4)", Y_a)], "Local KV Cache", "gpu0"),
                _gpu(1, "GPU 1 (DP-Attn Seq B)", [_mat("Seq B", toks_b), _op("→"), _mat("Y_B (2×4)", Y_b)], "Local KV Cache", "gpu1"),
            ],
        },
        {
            "title": "EP Step 2: MoE Router Gate & All-to-All Token Dispatch",
            "text": "The router gate G(Y) assigns each token to its Top-k Expert: 'cat' routes from GPU 0 → Expert 1 (GPU 1), while 'A' routes from GPU 1 → Expert 0 (GPU 0) via All-to-All Dispatch.",
            "rationale": "Every GPU holds only E/EP experts (scaling model capacity massively without growing FLOPs per token). Note: sparse Mixture-of-Heads (MoH) applies this same routing idea directly to attention heads.",
            "formula": "$$G(y) = \\text{TopK}(\\text{softmax}(y W_g)) \\xrightarrow{\\text{All-to-All Dispatch}} \\text{Expert}_e$$",
            "metrics": _metrics([gate_a, E0_in], 2 * T * d * 2, [], Y_a[1:2].size,
                                "O(k \\cdot T \\cdot d)", "O(T \\cdot d \\cdot E)", p["kv_eq_single"], "O(k \\cdot T \\cdot d)", "All-to-All Dispatch"),
            "elements": [
                _gpu(0, "GPU 0 (Gate → Expert 0)", [_mat("Gate A [E0,E1]", gate_a), _mat("E0 Batch (The,A)", E0_in)], "Owns Expert 0", "gpu0"),
                _comm("All-to-All Dispatch", "Swap routed tokens: O(k·T·d)", "bi"),
                _gpu(1, "GPU 1 (Gate → Expert 1)", [_mat("Gate B [E0,E1]", gate_b), _mat("E1 Batch (cat,dog)", E1_in)], "Owns Expert 1", "gpu1"),
            ],
        },
        {
            "title": "EP Step 3: Local Expert FFN & All-to-All Combine",
            "text": "GPU 0 runs Expert 0 on ['The', 'A'] and GPU 1 runs Expert 1 on ['cat', 'dog']. A second All-to-All Combine returns each token to its home GPU for the next Attention layer!",
            "rationale": "In DeepSeek-V3 DualPipe, these two All-to-All collectives are overlapped directly with Attention & Expert compute in adjacent micro-batches.",
            "formula": "$$Z_r = \\text{All-to-All}_{\\text{Combine}}\\big(\\text{FFN}_{E_r}(Y_{\\text{routed}})\\big)$$",
            "metrics": _metrics([E0_out, Out_a], 2 * 2 * d * d, [], E0_out[1:2].size,
                                "O(T \\cdot d)", "O(k \\cdot T \\cdot d \\cdot d_{ff})", p["kv_eq_single"], "O(k \\cdot T \\cdot d)", "All-to-All Combine"),
            "elements": [
                _gpu(0, "GPU 0 (Expert 0 → Home A)", [_mat("E0(The,A)", E0_out), _op("→"), _mat("Z_A (The,cat)", Out_a)], "Restored Seq A", "gpu0"),
                _comm("All-to-All Combine", "Return tokens: O(k·T·d)", "bi"),
                _gpu(1, "GPU 1 (Expert 1 → Home B)", [_mat("E1(cat,dog)", E1_out), _op("→"), _mat("Z_B (A,dog)", Out_b)], "Restored Seq B", "gpu1"),
            ],
        },
        {
            "title": "EP Hardware Footprint Summary (Per GPU)",
            "text": f"Per-GPU scaling bounds for {name} paired with Expert Parallelism (EP).",
            "rationale": "Attention runs locally (DP-Attn) with zero KV replication, while MoE FFN parameters scale by 1/EP at the cost of 2× All-to-All collectives per MoE layer.",
            "formula": "$$\\text{Per-GPU EP + DP-Attention Scaling}$$",
            "metrics": _summary_metrics(
                p["mem_eq_single"],
                p["flops_eq_single"],
                p["kv_eq_single"],
                "O(2k \\cdot T \\cdot d)",
                "2× All-to-All (MoE)",
            ),
            "elements": [],
        },
    ]


# ---------------------------------------------------------------------------
# 6. DATA PARALLELISM / FSDP (ZeRO-3, DP = 2)
# ---------------------------------------------------------------------------

def _generate_dp_fsdp_steps(variant: str, p: dict) -> list[dict]:
    rng = np.random.RandomState(42)
    T, d, d_k = 3, 4, 2
    name = p["name"]

    toks_a = [["The"], ["cat"], ["sat"]]
    toks_b = [["A"], ["dog"], ["ran"]]
    X_a = np.round(rng.randn(T, d), 1)
    X_b = np.round(rng.randn(T, d), 1)

    W_Q = np.round(rng.randn(d, d_k), 1)
    W_K = np.round(rng.randn(d, d_k), 1)
    W_V = np.round(rng.randn(d, d_k), 1)
    W_O = np.round(rng.randn(d_k, d), 1)

    # FSDP shards weights horizontally across DP=2 ranks
    W_Q_s0, W_Q_s1 = W_Q[0:2], W_Q[2:4]

    def _run_full(X: np.ndarray):
        Q, K, V = np.round(X @ W_Q, 2), np.round(X @ W_K, 2), np.round(X @ W_V, 2)
        if p["delta"]:
            S = np.round(0.9 * (K[0:1].T @ V[0:1]) + K[1:2].T @ V[1:2], 2)
            O = np.round(Q @ S, 2)
        else:
            S = (Q @ K.T) / np.sqrt(d_k)
            if p["causal"]:
                S = np.where(np.tril(np.ones((T, T))) == 1, S, -1e9)
            elif p["windowed"]:
                S = np.where((np.eye(T) + np.eye(T, k=1) + np.eye(T, k=-1)) == 1, S, -1e9)
            O = np.round(_softmax(S) @ V, 2)
        Y = np.round(O @ W_O, 2)
        return Q, K, V, O, Y

    Qa, Ka, Va, Oa, Ya = _run_full(X_a)
    Qb, Kb, Vb, Ob, Yb = _run_full(X_b)

    dW_Q_s0 = np.round(rng.randn(2, d_k) * 0.1, 2)
    dW_Q_s1 = np.round(rng.randn(2, d_k) * 0.1, 2)

    kv_single = p["kv_eq_single"].replace("O(", "").rstrip(")")
    kv_eq_dp = f"O(\\frac{{B}}{{DP}} \\cdot {kv_single})"
    flops_single = p["flops_eq_single"].replace("O(", "").rstrip(")")
    flops_eq_dp = f"O(\\frac{{B}}{{DP}} \\cdot {flops_single})"

    return [
        {
            "title": f"DP / FSDP Step 1: Sharded Batch + Sharded Weights ({name})",
            "text": "The batch splits across DP=2 GPUs (Seq A on GPU 0, Seq B on GPU 1). With FSDP / ZeRO-3, attention weights W_Q, W_K, W_V, W_O and optimizer states are ALSO sharded (1/DP per GPU)!",
            "rationale": "Standard DDP replicates all weights on every GPU; FSDP (ZeRO-3) eliminates weight, gradient, and optimizer redundancy by keeping only 1/DP of parameters resident at rest.",
            "formula": "$$\\text{Batch}_r = B/DP,\\quad \\theta_r^{\\text{FSDP}} = \\theta / DP$$",
            "metrics": _metrics([X_a, W_Q_s0], 0, [], 0,
                                "O(\\frac{|W|}{DP} + \\frac{B}{DP}Td)", "O(0)", "O(0)", "O(0)", "None"),
            "elements": [
                _gpu(0, "GPU 0 (Batch 0 + W Shard 0)", [_mat("Seq A", toks_a), _mat("W_Q[0:2]", W_Q_s0)], "1/DP Weights", "gpu0"),
                _gpu(1, "GPU 1 (Batch 1 + W Shard 1)", [_mat("Seq B", toks_b), _mat("W_Q[2:4]", W_Q_s1)], "1/DP Weights", "gpu1"),
            ],
        },
        {
            "title": "DP / FSDP Step 2: Just-in-Time All-Gather of Projection Weights",
            "text": "Right before this attention layer executes, FSDP performs an All-Gather (prefetched while the previous layer runs) so both GPUs temporarily hold the full W_Q, W_K, W_V, W_O matrices.",
            "rationale": "Only ONE layer's weights are materialized at a time—then remote shards are immediately freed after forward!",
            "formula": "$$W_{Q,K,V,O} = \\text{AllGather}(\\theta_0, \\theta_1)$$",
            "metrics": _metrics([W_Q, W_K, W_V, W_O], 0, [], W_Q.size * 4,
                                "O(|W_{\\text{layer}}|)", "O(0)", "O(0)", "O(|W_{\\text{layer}}|)", "All-Gather W"),
            "elements": [
                _gpu(0, "GPU 0", [_mat("Full W_Q (4×2)", W_Q)], "Temporary Full W", "gpu0"),
                _comm("All-Gather Weights", "Prefetched: O(|W_layer|)", "bi"),
                _gpu(1, "GPU 1", [_mat("Full W_Q (4×2)", W_Q)], "Temporary Full W", "gpu1"),
            ],
        },
        {
            "title": f"DP / FSDP Step 3: 100% Local {p['short']} Forward (Zero Attn Comm)",
            "text": f"Each GPU runs full {name} independently on its own sequence! Activations and KV caches never cross GPUs during the attention forward pass.",
            "rationale": "Because sequences in a batch are independent, DP/FSDP achieves perfect throughput scaling on attention as long as one sequence fits on a GPU.",
            "formula": "$$Y_A = \\text{Attn}(X_A),\\quad Y_B = \\text{Attn}(X_B) \\quad (\\text{Zero Attn Comm})$$",
            "metrics": _metrics([Oa, Ya], 4 * T * T * d_k, [Ka, Va], 0,
                                p["mem_eq_single"], flops_eq_dp, kv_eq_dp, "O(0)", "None"),
            "elements": [
                _gpu(0, "GPU 0 (Seq A Local)", [_mat("O_A", Oa), _op("→"), _mat("Y_A", Ya)], "Zero Attn Comm", "gpu0"),
                _gpu(1, "GPU 1 (Seq B Local)", [_mat("O_B", Ob), _op("→"), _mat("Y_B", Yb)], "Zero Attn Comm", "gpu1"),
            ],
        },
        {
            "title": "DP / FSDP Step 4: Backward Reduce-Scatter Gradients",
            "text": "During backpropagation, weight gradients ∇W are Reduce-Scattered (FSDP) or All-Reduced (DDP) across DP ranks so each GPU updates only its own 1/DP parameter & optimizer shard.",
            "rationale": "In inference (DP-only), there is no backward pass at all—DP simply serves B/DP independent user requests per GPU with zero inter-GPU communication!",
            "formula": "$$\\nabla \\theta_r = \\text{ReduceScatter}_{\\text{avg}}(\\nabla W_0, \\nabla W_1)$$",
            "metrics": _metrics([dW_Q_s0], 0, [Ka, Va], dW_Q_s0.size * 4,
                                "O(\\frac{|W|}{DP})", "O(0)", kv_eq_dp, "O(|W_{\\text{layer}}|)", "Reduce-Scatter ∇W"),
            "elements": [
                _gpu(0, "GPU 0 (Owns Shard 0)", [_mat("∇W_Q[0:2]", dW_Q_s0)], "Optimizer Shard 0", "gpu0"),
                _comm("Reduce-Scatter (∇W)", "Sync gradients: O(|W_layer|)", "bi"),
                _gpu(1, "GPU 1 (Owns Shard 1)", [_mat("∇W_Q[2:4]", dW_Q_s1)], "Optimizer Shard 1", "gpu1"),
            ],
        },
        {
            "title": "DP / FSDP Hardware Footprint Summary (Per GPU)",
            "text": f"Per-GPU scaling bounds for {name} under Data Parallelism / FSDP (ZeRO-3).",
            "rationale": "Shards batch B and persistent weights/optimizer by 1/DP with zero activation or KV-cache communication; combine with TP/CP/KVCP when a single sequence exceeds one GPU.",
            "formula": "$$\\text{Per-GPU DP / FSDP Scaling } (DP = P)$$",
            "metrics": _summary_metrics(
                "O(\\frac{|W|}{DP} + \\frac{B}{DP}\\text{Act})",
                flops_eq_dp,
                kv_eq_dp,
                "O(2|W|) \\text{ (Train)} / O(0) \\text{ (Inf)}",
                "All-Gather + Reduce-Scatter",
            ),
            "elements": [],
        },
    ]


# ---------------------------------------------------------------------------
# Overview Comparison Matrix per Variant
# ---------------------------------------------------------------------------

def _build_overview(variant: str, p: dict) -> list[dict]:
    """Build structured comparison rows for all 6 parallelisms for this attention variant."""
    h_kv_tp_status = "warn" if variant in ("multi_query", "deepseek_mla") else "ideal"
    tp_kv_eq = (
        "O(2 T d_k)\\,\\text{[Dup]}" if variant == "multi_query"
        else ("O(T d_c)\\,\\text{[Dup]}" if variant == "deepseek_mla"
              else ("O(\\frac{h}{TP} d_k^2)" if p["delta"]
                    else ("O(\\frac{2h_{kv}}{TP} T d_k)" if variant == "grouped_query"
                          else ("O(\\frac{2h}{TP} W d_k)" if p["windowed"]
                                else ("O(\\frac{2h}{TP} T_{enc} d_k)" if p["cross"]
                                      else "O(\\frac{2h}{TP} T d_k)")))))
    )
    tp_note = {
        "multi_query": "Q heads shard by TP, but single K/V (h_kv=1) MUST replicate on all TP ranks!",
        "grouped_query": "Clean KV sharding up to TP ≤ h_kv; if TP > h_kv, KV heads replicate.",
        "deepseek_mla": "W_Q, W_UK, W_UV, W_O shard by head, but shared c_KV bottleneck replicates under pure TP.",
        "delta_net": "Independent per-head state S (d_k×d_k) shards cleanly by 1/TP with zero recurrent comm.",
        "flash_attention": "Each TP rank runs SRAM-tiled FlashAttention independently on h/TP heads.",
        "windowed": "Each TP rank applies local banded mask independently on h/TP heads.",
        "cross": "Decoder Q and Encoder K/V both head-shard cleanly; 1 All-Reduce of O(T_dec·d).",
    }.get(variant, "Column-parallel QKV, local attention, row-parallel W_O + 1 All-Reduce (NVLink).")

    cp_status = "ideal" if variant in ("windowed", "deepseek_mla", "delta_net", "flash_attention", "self_causal", "grouped_query") else "supported"
    cp_comm = (
        "Halo P2P: O(2h·W·d_k)" if p["windowed"]
        else ("Latent Ring: O(T·d_c)" if p["mla"]
              else ("Prefix Scan: O(h·d_k²)" if p["delta"]
                    else ("Ring P2P: O(2h·T_enc·d_k)" if p["cross"]
                          else ("Ring P2P: O(2h_kv·T·d_k)" if variant == "grouped_query"
                                else ("Ring P2P: O(2·T·d_k)" if variant == "multi_query"
                                      else "Ring P2P: O(2h·T·d_k)")))))
    )
    cp_note = {
        "windowed": "Best-case CP! Only boundary Halo tokens (W/2) sent to neighbors—O(W) comm, no full ring.",
        "deepseek_mla": "Huge win: ring-passes compressed c_KV (d_c) instead of expanded K,V (~10–20× less traffic).",
        "delta_net": "Associative Prefix Scan sends only tiny O(h·d_k²) state carry—independent of sequence length T!",
        "self_causal": "Use Zig-Zag / Striped token assignment to balance lower-triangular compute 50/50 across GPUs.",
        "flash_attention": "Ring-FlashAttention overlaps KV P2P directly with online-softmax SRAM tiling.",
        "cross": "Shard Decoder Q (0 comm if Enc KV fits) or Ring-pass Encoder K,V for ultra-long contexts.",
        "multi_query": "Single KV head means very small Ring P2P payload O(2·T·d_k)!",
        "grouped_query": "Small h_kv shrinks Ring P2P volume by h/h_kv× compared to MHA.",
    }.get(variant, "Ring Attention (or Ulysses All-to-All) shards sequence T across GPUs with online softmax.")

    kvcp_status = "na" if p["delta"] else ("ideal" if variant in ("multi_query", "grouped_query", "deepseek_mla", "flash_attention", "self_causal") else "supported")
    kvcp_comm = "N/A (O(1) State)" if p["delta"] else ("Window Skip / O(h·d_k)" if p["windowed"] else "Bcast q + LSE: O(h·d_k)")
    kvcp_kv = (
        "O(h d_k^2)\\,\\text{[Const]}" if p["delta"]
        else ("O(\\frac{T}{KVCP} d_c)" if p["mla"]
              else ("O(\\frac{2h_{kv}}{KVCP} T d_k)" if variant == "grouped_query"
                    else ("O(\\frac{2}{KVCP} T d_k)" if variant == "multi_query"
                          else ("O(\\frac{2h}{KVCP} T_{enc} d_k)" if p["cross"]
                                else "O(\\frac{2h}{KVCP} T d_k)"))))
    )
    kvcp_note = {
        "delta_net": "Not needed! Rolling state S is O(d_k²) constant in T—no growing KV cache to shard.",
        "multi_query": "Solves MQA's TP bottleneck: shards sequence T of the shared KV cache with ZERO duplication!",
        "grouped_query": "Eliminates KV replication when GPUs > h_kv; multiplies decode HBM bandwidth by KVCP×.",
        "deepseek_mla": "Helix / Decode-CP shards tiny c_KV along T; broadcasts absorbed query and LSE-reduces O(h·d_k).",
        "flash_attention": "FlashDecoding (Split-KV) extends Flash's (m,l) stats across GPUs for high batch=1 occupancy.",
        "windowed": "Only ranks holding the recent W tokens run decode; older KV shards are skipped/evicted.",
        "cross": "Shards long Encoder KV cache across GPUs; broadcasts Decoder q_t and LSE-reduces.",
    }.get(variant, "Shards decode KV cache along T; broadcasts tiny q_t and LSE-reduces O(h·d_k)—zero KV movement.")

    ep_status = "ideal" if variant in ("deepseek_mla", "grouped_query", "delta_net") else "supported"
    ep_note = (
        "DeepSeek-V2/V3 signature: DP-Attention keeps tiny c_KV local (no duplication) while EP shards MoE Experts via All-to-All."
        if p["mla"]
        else f"Standard MoE design: {p['short']} runs in DP-Attention (local KV per GPU), paired with All-to-All Dispatch/Combine for FFN Experts."
    )

    return [
        {
            "id": "tp",
            "name": "TP — Tensor Parallelism",
            "short": "TP",
            "sharded_dim": "Heads (h / TP)",
            "status": h_kv_tp_status,
            "status_label": "KV Caveat" if h_kv_tp_status == "warn" else "Ideal (Intra-Node)",
            "kv_eq": tp_kv_eq,
            "comm": "1× All-Reduce: O(T·d)",
            "note": tp_note,
        },
        {
            "id": "cp",
            "name": "CP — Context Parallelism",
            "short": "CP",
            "sharded_dim": "Sequence (T / CP)",
            "status": cp_status,
            "status_label": "High Synergy" if cp_status == "ideal" else "Supported",
            "kv_eq": "O(h d_k^2)" if p["delta"] else ("O(\\frac{T}{CP} d_c)" if p["mla"] else f"O(\\frac{{1}}{{CP}} \\text{{KV}})"),
            "comm": cp_comm,
            "note": cp_note,
        },
        {
            "id": "kvcp",
            "name": "KVCP — KV-Cache Context Parallel",
            "short": "KVCP",
            "sharded_dim": "Decode KV Cache (T / KVCP)",
            "status": kvcp_status,
            "status_label": "N/A (O(1) State)" if kvcp_status == "na" else ("Ideal (Decode)" if kvcp_status == "ideal" else "Supported"),
            "kv_eq": kvcp_kv,
            "comm": kvcp_comm,
            "note": kvcp_note,
        },
        {
            "id": "pp",
            "name": "PP — Pipeline Parallelism",
            "short": "PP",
            "sharded_dim": "Layers (L / PP)",
            "status": "supported",
            "status_label": "Ideal (Inter-Node)",
            "kv_eq": "O(\\frac{L}{PP} \\text{KV}_{\\text{layer}})",
            "comm": "P2P Send/Recv: O(T·d)/stage",
            "note": "Zero intra-layer attention comm! Cuts per-GPU weights & multi-layer KV by 1/PP; watch 1F1B pipeline bubble.",
        },
        {
            "id": "ep",
            "name": "EP — Expert Parallelism (+ Attn)",
            "short": "EP",
            "sharded_dim": "FFN Experts (E / EP) + DP-Attn",
            "status": ep_status,
            "status_label": "Signature Pairing" if ep_status == "ideal" else "MoE Layer Pairing",
            "kv_eq": p["kv_eq_single"],
            "comm": "2× All-to-All: O(2k·T·d)",
            "note": ep_note,
        },
        {
            "id": "dp_fsdp",
            "name": "DP / FSDP — Data & Weight Sharding",
            "short": "DP / FSDP",
            "sharded_dim": "Batch (B / DP) & Weights (W / DP)",
            "status": "ideal",
            "status_label": "Universal Baseline",
            "kv_eq": "O(\\frac{B}{DP} \\text{KV}_{\\text{seq}})",
            "comm": "All-Gather + Reduce-Scatter (Train) / O(0) (Inf)",
            "note": "Zero attention activation/KV comm; FSDP shards weights & optimizer states by 1/DP across replicas.",
        },
    ]


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def generate_parallelisms(variant: str) -> dict[str, Any]:
    """Return all parallelism step sequences and comparison overview for a variant."""
    profile = VARIANT_PROFILES[variant]
    return {
        "modes": {
            "tp": _generate_tp_steps(variant, profile),
            "cp": _generate_cp_steps(variant, profile),
            "kvcp": _generate_kvcp_steps(variant, profile),
            "pp": _generate_pp_steps(variant, profile),
            "ep": _generate_ep_steps(variant, profile),
            "dp_fsdp": _generate_dp_fsdp_steps(variant, profile),
        },
        "overview": _build_overview(variant, profile),
        "citations": PARALLELISM_CITATIONS,
    }
