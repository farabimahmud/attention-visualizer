import os
from flask import Flask, jsonify, render_template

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
    return jsonify({"steps": vis.generate_steps()})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
