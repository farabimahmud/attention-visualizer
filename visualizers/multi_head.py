import numpy as np
from .base import BaseAttentionVisualizer


class MultiHeadAttention(BaseAttentionVisualizer):
    """Multi-Head Attention: independent Q/K/V sets per head, concatenated."""

    def generate_steps(self):
        steps = []
        words = ["The", "cat", "sat"]
        words_2d = [[w] for w in words]
        X = np.round(self.rng.randn(self.T, self.d), 1)

        steps.append({
            "title": "Process: Text to Vector (MHA)",
            "text": "Same as baseline context formulation.",
            "rationale": "Starts homogeneously for all heads.",
            "formula": "$$X = \\text{Embed}(\\text{Tokens})$$",
            "metrics": self.build_metrics([X], 0, [], "O(T \\cdot d)", "O(T \\cdot d)", "O(0)"),
            "elements": [
                self.build_matrix("Tokens", words_2d),
                self.build_operator("→"),
                self.build_matrix("X", X)
            ]
        })

        # Head 1 (reusing baseline weights d_k=2)
        Q1 = np.round(X @ self.W_Q, 2)
        K1 = np.round(X @ self.W_K, 2)
        V1 = np.round(X @ self.W_V, 2)

        # Head 2 (separate RNG stream for visual variety)
        rng2 = np.random.RandomState(99)
        W_Q2 = np.round(rng2.randn(self.d, self.d_k), 1)
        W_K2 = np.round(rng2.randn(self.d, self.d_k), 1)
        W_V2 = np.round(rng2.randn(self.d, self.d_k), 1)
        W_O_mha = np.round(rng2.randn(self.d_k * 2, self.d), 1)

        Q2 = np.round(X @ W_Q2, 2)
        K2 = np.round(X @ W_K2, 2)
        V2 = np.round(X @ W_V2, 2)

        h = 2  # number of heads
        proj_flops = h * 3 * 2 * self.T * self.d * self.d_k
        steps.append({
            "title": "Process: Multi-Head Parallel Projections",
            "text": "Generate completely separate Q, K, V sets for each attention head (Here: 2 Heads).",
            "rationale": "Multiple heads allow the model to specialize and pay attention to varying semantic subspaces simultaneously.",
            "formula": "$$Q_i=X W_{Q_i}, K_i=X W_{K_i}, V_i=X W_{V_i}$$",
            "metrics": self.build_metrics([Q1, K1, V1, Q2, K2, V2], proj_flops, [K1, V1, K2, V2], "O(h \\cdot T \\cdot d_k)", "O(h \\cdot T \\cdot d \\cdot d_k)", "O(h \\cdot T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Q1", Q1),
                self.build_operator("|"),
                self.build_matrix("K1", K1),
                self.build_operator("|"),
                self.build_matrix("V1", V1),
                self.build_operator("|||"),
                self.build_matrix("Q2", Q2),
                self.build_operator("|"),
                self.build_matrix("K2", K2),
                self.build_operator("|"),
                self.build_matrix("V2", V2)
            ]
        })

        S1 = np.round((Q1 @ K1.T) / np.sqrt(self.d_k), 2)
        S2 = np.round((Q2 @ K2.T) / np.sqrt(self.d_k), 2)
        A1 = np.round(self.softmax(S1), 3)
        A2 = np.round(self.softmax(S2), 3)
        attn_flops = h * (2 * self.T * self.T * self.d_k + 3 * self.T * self.T)

        steps.append({
            "title": "Process: Independent Scaled Dot-Product & Softmax",
            "text": "Compute attention probabilities independently per head.",
            "rationale": "Notice how Head 1 (A1) and Head 2 (A2) matrices can freely distribute weights to completely different correlations.",
            "formula": "$$A_i = \\text{softmax}(Q_i K_i^T / \\sqrt{d_{k}})$$",
            "metrics": self.build_metrics([A1, A2], attn_flops, [K1, V1, K2, V2], "O(h \\cdot T^2)", "O(h \\cdot T^2 \\cdot d_k)", "O(h \\cdot T \\cdot d_k)"),
            "elements": [
                self.build_matrix("A1 (Head 1)", A1),
                self.build_operator("||"),
                self.build_matrix("A2 (Head 2)", A2)
            ]
        })

        O1 = np.round(A1 @ V1, 2)
        O2 = np.round(A2 @ V2, 2)
        ctx_flops = h * 2 * self.T * self.T * self.d_k

        steps.append({
            "title": "Process: Subspace Context Vectors",
            "text": "Calculate output contexts independently.",
            "rationale": "Each head gathers feature intelligence exclusively within its own learned dimensional subspace.",
            "formula": "$$O_i = A_i V_i$$",
            "metrics": self.build_metrics([O1, O2], ctx_flops, [K1, V1, K2, V2], "O(h \\cdot T \\cdot d_k)", "O(h \\cdot T^2 \\cdot d_k)", "O(h \\cdot T \\cdot d_k)"),
            "elements": [
                self.build_matrix("O1", O1),
                self.build_operator("||"),
                self.build_matrix("O2", O2)
            ]
        })

        # Concatenate horizontally
        O_cat = np.concatenate((O1, O2), axis=1)

        steps.append({
            "title": "Process: Multi-Head Concatenation",
            "text": "Join the outputs of all heads together into one contiguous matrix.",
            "rationale": "Merges the diverse learned subspaces back into a single spanning tensor capable of holding all insights.",
            "formula": "$$O_{cat} = \\text{Concat}(O_1, O_2)$$",
            "metrics": self.build_metrics([O_cat], 0, [K1, V1, K2, V2], "O(T \\cdot h \\cdot d_k)", "O(0)", "O(h \\cdot T \\cdot d_k)"),
            "elements": [
                self.build_matrix("O1", O1),
                self.build_operator("⊕"),
                self.build_matrix("O2", O2),
                self.build_operator("="),
                self.build_matrix("O_cat (3x4)", O_cat)
            ]
        })

        Y = np.round(O_cat @ W_O_mha, 2)
        up_flops = 2 * self.T * (self.d_k * h) * self.d
        steps.append({
            "title": "Process: MHA Final Up Projection",
            "text": "Multiply concatenated payload by unified output weight matrix W_O.",
            "rationale": "A linear recombination step letting features from Head 1 natively interact with properties detected by Head 2.",
            "formula": "$$Y = O_{cat} W_O$$",
            "metrics": self.build_metrics([Y], up_flops, [K1, V1, K2, V2], "O(T \\cdot d)", "O(T \\cdot h \\cdot d_k \\cdot d)", "O(h \\cdot T \\cdot d_k)"),
            "elements": [
                self.build_matrix("O_cat", O_cat),
                self.build_operator("×"),
                self.build_matrix("W_O (4x4)", W_O_mha),
                self.build_operator("="),
                self.build_matrix("Y", Y)
            ]
        })

        steps.append({
            "title": "Hardware Footprint Summary",
            "text": "Total theoretical scaling bounds for this architecture.",
            "rationale": "Parametric equations dictating resource utilization.",
            "formula": "$$\\text{Totals Breakdown}$$",
            "metrics": self.build_summary_metrics("O(h \\cdot T^2)", "O(h \\cdot T^2 \\cdot d_k)", "O(2 \\cdot h \\cdot T \\cdot d_k)"),
            "elements": [
                self.build_operator("Peak Memory: $$O(h \\cdot T^2)$$"),
                self.build_operator("Total FLOPs: $$O(h \\cdot T^2 \\cdot d_k)$$"),
                self.build_operator("Total KV Cache: $$O(2 \\cdot h \\cdot T \\cdot d_k)$$")
            ]
        })

        return steps
