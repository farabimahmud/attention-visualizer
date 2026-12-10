# Attention Mechanism Visualizer

An interactive, step-by-step visualizer for understanding how attention mechanisms work in modern transformers. Walk through the exact matrix operations — from raw token embeddings to final context vectors — with real numerical values, LaTeX-rendered formulas, and per-step complexity metrics.

<p align="center">
  <img src="docs/screenshot_projections.png" width="90%" alt="Q, K, V projection step showing matrix multiplication with real values">
</p>

## Supported Architectures

The visualizer covers **10 attention variants** organized by category:

| Category | Variant | Key Idea |
|----------|---------|----------|
| **Context Types** | Bidirectional Self | Full pairwise attention (BERT-style) |
| | Causal Masked | Lower-triangular mask for autoregressive generation (GPT-style) |
| | Cross Attention | Decoder queries against encoder context (translation) |
| **Architectures** | Multi-Head (MHA) | Independent Q/K/V per head, concatenated |
| | Multi-Query (MQA) | Multiple Q heads, single shared K/V |
| | Grouped-Query (GQA) | Q heads grouped to share KV pairs (Llama-2/3) |
| **Efficient** | Windowed (Local) | Banded mask restricting attention to neighbors |
| **Hardware** | Flash Attention | Tiled SRAM computation avoiding O(N²) HBM materialization |
| **Linear / SSM** | DeepSeek MLA | Compressed KV cache via latent bottleneck |
| | DeltaNet (KDA) | Linear recurrent attention with rolling hidden state |

## Features

- **Step-by-step walkthrough** — click through each operation (embedding → projection → scores → softmax → context → output)
- **Distributed Parallelism Visualizer (all 10 attentions)** — toggle between **Single GPU**, **TP** (Tensor Parallel), **CP** (Context Parallel — Ring / Zig-Zag Causal / Halo / Latent Ring / Prefix Scan), **KVCP** (KV-Cache Context Parallel — Decode Split-KV / FlashDecoding / Helix), **PP** (Pipeline Parallel + 1F1B schedule), **EP** (Expert Parallel + DP-Attention MoE), **DP / FSDP** (ZeRO-3), and an interactive **Compare All** matrix
- **Real matrix values** — deterministic numerical outputs so you can verify both single-GPU and sharded multi-GPU math by hand (e.g., TP partial sums, KVCP online-softmax LSE merges)
- **LaTeX formulas** — MathJax-rendered equations for every step
- **Complexity & communication metrics** — per-step and per-GPU memory, FLOPs, KV cache, and collective communication volume
- **Keyboard navigation** — use `←` / `→` arrow keys or `Space` to step through
- **Architecture comparison** — switch variants or parallelisms instantly while preserving your active parallelism mode

<p align="center">
  <img src="docs/screenshot_causal_mask.png" width="45%" alt="Causal masking step showing -∞ in upper triangle">
  <img src="docs/screenshot_flash_attention.png" width="45%" alt="Flash Attention tiling update with running max/sum trackers">
</p>

## Quick Start

```bash
# Clone
git clone https://github.com/farabimahmud/attention-visualizer.git
cd attention-visualizer

# Set up environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Run
python app.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser.

## Project Structure

```
attention-visualizer/
├── app.py                  # Flask server + API routes
├── requirements.txt        # Dependencies (Flask, NumPy)
├── templates/
│   └── index.html          # Main page template
├── static/
│   ├── app.js              # Step navigation, rendering, keyboard controls
│   └── styles.css          # Beamer-inspired academic styling
├── visualizers/
│   ├── base.py             # Base class: RNG, softmax, matrix builders, metrics
│   ├── bidirectional.py    # Bidirectional self-attention
│   ├── causal.py           # Causal masked self-attention
│   ├── cross.py            # Cross (encoder-decoder) attention
│   ├── multi_head.py       # Multi-Head Attention (MHA)
│   ├── multi_query.py      # Multi-Query Attention (MQA)
│   ├── grouped_query.py    # Grouped-Query Attention (GQA)
│   ├── windowed.py         # Windowed / local attention
│   ├── flash.py            # Flash Attention (tiled SRAM)
│   ├── deepseek_mla.py     # DeepSeek Multi-head Latent Attention
│   ├── delta_net.py        # DeltaNet / KDA (linear recurrent)
│   └── parallelism.py      # TP/CP/KVCP/PP/EP/DP-FSDP step generators & overview
└── docs/
    └── *.png               # Screenshots for README
```

## How It Works

### Backend

Each attention variant is a Python class extending `BaseAttentionVisualizer`. The `generate_steps()` method returns a list of step dictionaries, each containing:

```python
{
    "title": "Process: Attention Scores",
    "text": "Measure how much each token attends to others.",
    "rationale": "Calculates exact pairwise relevance.",
    "formula": "$$S = Q K^T$$",                  # LaTeX (MathJax)
    "metrics": {                                  # Real computed values
        "memory":   {"val": 9,  "eq": "O(T^2)"},
        "compute":  {"val": 36, "eq": "O(T^2 \\cdot d_k)"},
        "kv_cache": {"val": 12, "eq": "O(T \\cdot d_k)"}
    },
    "elements": [                                 # Visual matrix/operator layout
        {"type": "matrix", "label": "Q", "data": [[...]]},
        {"type": "operator", "value": "×"},
        {"type": "matrix", "label": "K^T", "data": [[...]]}
    ]
}
```

The Flask API serves these steps as JSON at `/api/attention/<variant>`.

### Frontend

The JavaScript stepper fetches steps from the API and renders them:
- **Matrices** are drawn as CSS grids with bracket pseudo-elements
- **Formulas** are typeset by MathJax 3
- **Metrics** update live with both values and parametric equations

### Adding a New Variant

1. Create `visualizers/my_variant.py` extending `BaseAttentionVisualizer`
2. Implement `generate_steps()` returning a list of step dicts
3. Register in `visualizers/__init__.py` and `app.py`'s `VISUALIZERS` dict
4. Add a button with `data-variant="my_variant"` in `templates/index.html`

## Default Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `T` | 3 | Sequence length (number of tokens) |
| `d` | 4 | Embedding dimension |
| `d_k` | 2 | Head dimension (key/query/value size) |

These are intentionally small so every matrix fits on screen and students can trace computations by hand. Flash Attention uses `T=4` (to demonstrate block size 2) and DeltaNet uses `T=2` (to trace recurrent logic).

## Dependencies

- **Python 3.10+**
- **Flask** ≥ 3.0
- **NumPy** ≥ 1.24
- **MathJax 3** (loaded from CDN)

## License

MIT
