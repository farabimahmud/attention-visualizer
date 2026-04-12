import numpy as np
from .base import BaseAttentionVisualizer


class WindowedAttention(BaseAttentionVisualizer):
    """Windowed (local) attention with a banded masking pattern."""

    def generate_steps(self):
        steps = []
        words = ["The", "cat", "sat"]
        words_2d = [[w] for w in words]
        X = np.round(self.rng.randn(self.T, self.d), 1)
        W = 3  # window size (self + 1 neighbor each side)

        steps.append({
            "title": "Process: Text to Vector Setup",
            "text": "Standard embedding pass.",
            "rationale": "Windowed (Local) attention only modifies the geometry of the routing phase.",
            "formula": "$$X$$",
            "metrics": self.build_metrics([X], 0, [], "O(T \\cdot d)", "O(T \\cdot d)", "O(0)"),
            "elements": [self.build_matrix("Tokens", words_2d), self.build_operator("→"), self.build_matrix("X", X)]
        })

        Q = np.round(X @ self.W_Q, 2)
        K = np.round(X @ self.W_K, 2)
        V = np.round(X @ self.W_V, 2)

        scores = np.round(Q @ K.T, 2)
        scaled_scores = np.round(scores / np.sqrt(self.d_k), 2)
        score_flops = 2 * self.T * self.T * self.d_k + self.T * self.T

        steps.append({
            "title": "Process: Base Score Computation",
            "text": "Determine full relevance between tokens locally.",
            "rationale": "Even if we block distant relations locally, we establish neighboring correlations first.",
            "formula": "$$S_{scaled}$$",
            "metrics": self.build_metrics([scaled_scores], score_flops, [K, V], "O(T^2)", "O(T^2 \\cdot d_k)", "O(T \\cdot d_k)"),
            "elements": [self.build_matrix("Q", Q), self.build_operator("×"), self.build_matrix("K^T", K.T), self.build_operator("="), self.build_matrix("Scaled Scores", scaled_scores)]
        })

        # BANDED MASK (Local Window size = 1 neighbor)
        mask = np.eye(self.T) + np.eye(self.T, k=1) + np.eye(self.T, k=-1)
        visual_masked = scaled_scores.astype(object)
        visual_masked[mask == 0] = "-∞"

        steps.append({
            "title": "Process: Local/Windowed Masking (Sparsity)",
            "text": "Zero out relationships beyond neighboring boundaries (+/- 1 token distance).",
            "rationale": "Restricting interactions to local sliding windows fundamentally avoids O(N^2) complexity on massive sequences.",
            "formula": "$$S_{masked} = S_{scaled} * \\text{LocalWindow}$$",
            "metrics": self.build_metrics([scaled_scores], self.T * self.T, [K, V], "O(T \\cdot W)", "O(T \\cdot W)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Scaled", scaled_scores),
                self.build_operator("mask"),
                self.build_matrix("Masked", visual_masked.tolist())
            ]
        })

        attn_weights = np.round(self.softmax(np.where(mask == 1, scaled_scores, -1e9)), 3)
        steps.append({
            "title": "Process: Softmax (Sparse)",
            "text": "Probabilities strictly confined to local spatial neighborhood.",
            "rationale": "Faraway entities are completely ignored (-1e9 -> 0).",
            "formula": "$$A = \\text{softmax}(S_{masked})$$",
            "metrics": self.build_metrics([attn_weights], 3 * self.T * W, [K, V], "O(T \\cdot W)", "O(T \\cdot W)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Masked", visual_masked.tolist()),
                self.build_operator("→"),
                self.build_matrix("A (Banded)", attn_weights)
            ]
        })

        output = np.round(attn_weights @ V, 2)
        final_out = np.round(output @ self.W_O, 2)
        ctx_flops = 2 * self.T * W * self.d_k + 2 * self.T * self.d_k * self.d
        steps.append({
            "title": "Process: Context Mapping",
            "text": "Final local mapping.",
            "rationale": "Context is built solely from immediate local vicinity.",
            "formula": "$$Y = (A V) W_O$$",
            "metrics": self.build_metrics([final_out], ctx_flops, [K, V], "O(T \\cdot d)", "O(T \\cdot W \\cdot d_k)", "O(T \\cdot d_k)"),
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
            "metrics": self.build_summary_metrics("O(T \\cdot W)", "O(T \\cdot W \\cdot d_k)", "O(2 \\cdot T \\cdot d_k)"),
            "elements": [
                 self.build_operator("Peak Memory: $$O(T \\cdot W)$$"),
                 self.build_operator("Total FLOPs: $$O(T \\cdot W \\cdot d_k)$$"),
                 self.build_operator("Total KV Cache: $$O(2 \\cdot T \\cdot d_k)$$")
            ]
        })

        return steps
