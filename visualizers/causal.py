import numpy as np
from .base import BaseAttentionVisualizer


class CausalSelfAttention(BaseAttentionVisualizer):
    """Causal (autoregressive) self-attention with lower-triangular masking."""

    def generate_steps(self):
        steps = []
        words = ["The", "cat", "sat"]
        words_2d = [[w] for w in words]
        X = np.round(self.rng.randn(self.T, self.d), 1)

        steps.append({
            "title": "Process: Text to Vector (Causal Sequence)",
            "text": "Autoregressive generation means tokens are predicted strictly left-to-right.",
            "rationale": "Models like GPT cannot peer into the future of a sequence during text generation.",
            "formula": "$$X = \\text{Embed}(\\text{Tokens})$$",
            "metrics": self.build_metrics([X], 0, [], "O(T \\cdot d)", "O(T \\cdot d)", "O(0)"),
            "elements": [
                self.build_matrix("Tokens", words_2d),
                self.build_operator("→"),
                self.build_matrix("X", X)
            ]
        })

        Q = np.round(X @ self.W_Q, 2)
        K = np.round(X @ self.W_K, 2)
        V = np.round(X @ self.W_V, 2)
        proj_flops = 3 * 2 * self.T * self.d * self.d_k
        steps.append({
            "title": "Process: Down Projections",
            "text": "Calculate Queries, Keys, Values universally for the past tokens.",
            "rationale": "Same mechanism as bidirectional, identifying search geometries.",
            "formula": "$$Q=X W_Q, K=X W_K, V=X W_V$$",
            "metrics": self.build_metrics([Q, K, V], proj_flops, [K, V], "O(T \\cdot d_k)", "O(T \\cdot d \\cdot d_k)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("X", X),
                self.build_operator("×"),
                self.build_matrix("W_Q", self.W_Q),
                self.build_operator("="),
                self.build_matrix("Q", Q),
                self.build_operator("|"),
                self.build_matrix("K", K),
                self.build_operator("|"),
                self.build_matrix("V", V)
            ]
        })

        scores = np.round(Q @ K.T, 2)
        scaled_scores = np.round(scores / np.sqrt(self.d_k), 2)
        score_flops = 2 * self.T * self.T * self.d_k + self.T * self.T

        steps.append({
            "title": "Process: Attention Scores & Scaling",
            "text": "Compute and scale exact relevance.",
            "rationale": "Standard scaling, but we immediately notice future tokens interacting.",
            "formula": "$$S_{scaled} = \\frac{Q K^T}{\\sqrt{d_k}}$$",
            "metrics": self.build_metrics([scaled_scores], score_flops, [K, V], "O(T^2)", "O(T^2 \\cdot d_k)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Q", Q),
                self.build_operator("×"),
                self.build_matrix("K^T", K.T),
                self.build_operator("→"),
                self.build_matrix("Scaled Scores", scaled_scores)
            ]
        })

        # CAUSAL MASKING STEP
        mask = np.tril(np.ones((self.T, self.T)))
        visual_masked = scaled_scores.astype(object)
        visual_masked[mask == 0] = "-∞"

        steps.append({
            "title": "Process: Causal Masking",
            "text": "Overwrite future-referencing scores with negative infinity.",
            "rationale": "This explicit block ensures the softmax function evaluates 'future' weights exactly to 0%.",
            "formula": "$$S_{masked} = S_{scaled} + M$$",
            "metrics": self.build_metrics([scaled_scores], self.T * self.T, [K, V], "O(T^2)", "O(T^2)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Scaled", scaled_scores),
                self.build_operator("mask"),
                self.build_matrix("Masked", visual_masked.tolist())
            ]
        })

        attn_weights = np.round(self.softmax(np.where(mask == 1, scaled_scores, -1e9)), 3)
        steps.append({
            "title": "Process: Softmax (Causal)",
            "text": "The negative infinities are crushed entirely into exactly 0 probabilities.",
            "rationale": "Strict bounds enforcing a causal past-only weighted average.",
            "formula": "$$A = \\text{softmax}(S_{masked})$$",
            "metrics": self.build_metrics([attn_weights], 3 * self.T * self.T, [K, V], "O(T^2)", "O(T^2)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Masked", visual_masked.tolist()),
                self.build_operator("→"),
                self.build_operator("softmax"),
                self.build_operator("="),
                self.build_matrix("A (Lower Triangular)", attn_weights)
            ]
        })

        output = np.round(attn_weights @ V, 2)
        final_out = np.round(output @ self.W_O, 2)
        ctx_flops = 2 * self.T * self.T * self.d_k + 2 * self.T * self.d_k * self.d
        steps.append({
            "title": "Process: Context & Final Up Projection",
            "text": "Calculate final values safely without future contamination.",
            "rationale": "The output stream maintains true autoregressive boundaries natively.",
            "formula": "$$Y = (A V) W_O$$",
            "metrics": self.build_metrics([final_out], ctx_flops, [K, V], "O(T \\cdot d)", "O(T^2 \\cdot d_k)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("A", attn_weights),
                self.build_operator("×"),
                self.build_matrix("V", V),
                self.build_operator("→"),
                self.build_matrix("Output", final_out)
            ]
        })

        steps.append({
            "title": "Hardware Footprint Summary",
            "text": "Total theoretical scaling bounds for this architecture.",
            "rationale": "Parametric equations dictating resource utilization.",
            "formula": "$$\\text{Totals Breakdown}$$",
            "metrics": self.build_summary_metrics("O(T^2)", "O(T^2 \\cdot d)", "O(T \\cdot d)"),
            "elements": [
                self.build_operator("Peak Memory: $$O(T^2)$$"),
                self.build_operator("Total FLOPs: $$O(T^2 \\cdot d)$$"),
                self.build_operator("Total KV Cache: $$O(T \\cdot d)$$")
            ]
        })

        return steps
