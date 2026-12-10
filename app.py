import os
from flask import Flask, jsonify, render_template

from visualizers.i18n import merge_translations, UI_TRANSLATIONS, CITATIONS
from visualizers.parallelism import generate_parallelisms
from visualizers import (
    BidirectionalSelfAttention,
    CausalSelfAttention,
    CrossAttention,
    MultiHeadAttention,
    WindowedAttention,
    MultiQueryAttention,
    GroupedQueryAttention,
    FlashAttention,
    DeepSeekMLA,
    DeltaNet
)

app = Flask(__name__)

VISUALIZERS = {
    'self_bidirectional': BidirectionalSelfAttention,
    'self_causal': CausalSelfAttention,
    'cross': CrossAttention,
    'multi_head': MultiHeadAttention,
    'windowed': WindowedAttention,
    'multi_query': MultiQueryAttention,
    'grouped_query': GroupedQueryAttention,
    'flash_attention': FlashAttention,
    'deepseek_mla': DeepSeekMLA,
    'delta_net': DeltaNet
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/attention/<variant>')
def get_attention(variant):
    cls = VISUALIZERS.get(variant)
    if cls is None:
        return jsonify({
            "error": f"Unknown variant '{variant}'",
            "available": list(VISUALIZERS.keys())
        }), 404

    vis = cls()
    steps = merge_translations(variant, vis.generate_steps())
    parallelisms = generate_parallelisms(variant)
    return jsonify({
        "steps": steps,
        "parallelisms": parallelisms["modes"],
        "parallelism_overview": parallelisms["overview"],
        "parallelism_citations": parallelisms["citations"],
        "ui_bn": UI_TRANSLATIONS,
        "citations": CITATIONS.get(variant, []),
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
