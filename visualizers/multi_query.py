import numpy as np
from .base import BaseAttentionVisualizer


class MultiQueryAttention(BaseAttentionVisualizer):
    """Multi-Query Attention: multiple Q heads, single shared K/V."""

    def generate_steps(self):
        steps = []
        words = ["The", "cat", "sat"]
        words_2d = [[w] for w in words]
        X = np.round(self.rng.randn(self.T, self.d), 1)

        steps.append({
            "title": "Process: Text to Vector (MQA)",
            "text": "Same as baseline context formulation.",
            "rationale": "Starts homogeneously before branching queries.",
            "formula": "$$X = \\text{Embed}(\\text{Tokens})$$",
            "metrics": self.build_metrics([X], 0, [], "O(T \\cdot d)", "O(T \\cdot d)", "O(0)"),
            "elements": [self.build_matrix("Tokens", words_2d), self.build_operator("→"), self.build_matrix("X", X)]
        })

        # Multiple Queries
        Q1 = np.round(X @ self.W_Q, 2)
        rng2 = np.random.RandomState(99)
        W_Q2 = np.round(rng2.randn(self.d, self.d_k), 1)
        Q2 = np.round(X @ W_Q2, 2)

        # ONE Shared Key and Value (using base weights)
        K_shared = np.round(X @ self.W_K, 2)
        V_shared = np.round(X @ self.W_V, 2)

        h = 2  # number of query heads
        # FLOPs: h Q projections + 1 K projection + 1 V projection
        proj_flops = (h + 2) * 2 * self.T * self.d * self.d_k
        steps.append({
            "title": "Process: Multi-Query Projections",
            "text": "Generate multiple Queries, but drastically compress memory by generating only ONE shared Key and Value cache mechanism.",
            "rationale": "KV Caching dominates memory during GenAI decoding. MQA solves this by forcing all query heads to interrogate the EXACT same memory bank.",
            "formula": "$$Q_i=X W_{Q_i}, K=X W_{K}, V=X W_{V}$$",
            "metrics": self.build_metrics([Q1, Q2, K_shared, V_shared], proj_flops, [K_shared, V_shared], "O(h \\cdot T \\cdot d_k)", "O((h+2) \\cdot T \\cdot d \\cdot d_k)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Q1 (Head 1)", Q1),
                self.build_operator("||"),
                self.build_matrix("Q2 (Head 2)", Q2),
                self.build_operator("|"),
                self.build_matrix("Shared K", K_shared),
                self.build_matrix("Shared V", V_shared)
            ]
        })

        S1 = np.round((Q1 @ K_shared.T) / np.sqrt(self.d_k), 2)
        S2 = np.round((Q2 @ K_shared.T) / np.sqrt(self.d_k), 2)
        A1 = np.round(self.softmax(S1), 3)
        A2 = np.round(self.softmax(S2), 3)
        attn_flops = h * (2 * self.T * self.T * self.d_k + 3 * self.T * self.T)

        steps.append({
            "title": "Process: Broad-Casted Scales & Softmax",
            "text": "Each independent Query Head calculates its dot product against the SAME shared Key.",
            "rationale": "Different queries interrogate the same memory bank differently, resulting in distinct probabilistic attention layouts.",
            "formula": "$$A_i = \\text{softmax}(Q_i K_{shared}^T / \\sqrt{d_k})$$",
            "metrics": self.build_metrics([A1, A2], attn_flops, [K_shared, V_shared], "O(h \\cdot T^2)", "O(h \\cdot T^2 \\cdot d_k)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("A1 (Q1 x K)", A1),
                self.build_operator("||"),
                self.build_matrix("A2 (Q2 x K)", A2)
            ]
        })

        O1 = np.round(A1 @ V_shared, 2)
        O2 = np.round(A2 @ V_shared, 2)
        O_cat = np.concatenate((O1, O2), axis=1)
        ctx_flops = h * 2 * self.T * self.T * self.d_k

        steps.append({
            "title": "Process: Context Aggregation",
            "text": "Both heads multiply their unique weights against the SAME shared Value, then concatenate them horizontally.",
            "rationale": "Contexts are pulled from the identical payload, but weighted entirely by query-specific relevance mechanics.",
            "formula": "$$O_{cat} = \\text{Concat}( A_1 V, A_2 V )$$",
            "metrics": self.build_metrics([O_cat], ctx_flops, [K_shared, V_shared], "O(T \\cdot h \\cdot d_k)", "O(h \\cdot T^2 \\cdot d_k)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("O1", O1),
                self.build_operator("concat"),
                self.build_matrix("O2", O2),
                self.build_operator("="),
                self.build_matrix("O_cat (3x4)", O_cat)
            ]
        })

        W_O = np.round(rng2.randn(self.d_k * h, self.d), 1)
        Y = np.round(O_cat @ W_O, 2)
        up_flops = 2 * self.T * (self.d_k * h) * self.d

        steps.append({
            "title": "Process: Final Up Projection",
            "text": "Map back to residual stream dimensionality.",
            "rationale": "A linear recombination over the concatenated outputs mapping back to sequence dimension d.",
            "formula": "$$Y = O_{cat} W_O$$",
            "metrics": self.build_metrics([Y], up_flops, [K_shared, V_shared], "O(T \\cdot d)", "O(T \\cdot h \\cdot d_k \\cdot d)", "O(T \\cdot d_k)"),
            "elements": [
                 self.build_matrix("O_cat", O_cat),
                 self.build_operator("×"),
                 self.build_matrix("W_O", W_O),
                 self.build_operator("="),
                 self.build_matrix("Y (Output)", Y)
            ]
        })

        steps.append({
            "title": "Hardware Footprint Summary",
            "text": "Total theoretical scaling bounds for this architecture.",
            "rationale": "Parametric equations dictating resource utilization.",
            "formula": "$$\\text{Totals Breakdown}$$",
            "metrics": self.build_summary_metrics("O(h \\cdot T^2)", "O(h \\cdot T^2 \\cdot d_k)", "O(2 \\cdot T \\cdot d_k)"),
            "elements": [
                 self.build_operator("Peak Memory: $$O(h \\cdot T^2)$$"),
                 self.build_operator("Total FLOPs: $$O(h \\cdot T^2 \\cdot d_k)$$"),
                 self.build_operator("Total KV Cache: $$O(2 \\cdot T \\cdot d_k)$$")
            ]
        })

        return steps
