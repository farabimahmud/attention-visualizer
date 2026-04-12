import numpy as np
from .base import BaseAttentionVisualizer


class GroupedQueryAttention(BaseAttentionVisualizer):
    """Grouped-Query Attention: Q heads grouped to share KV pairs (Llama-2/3 style)."""

    def generate_steps(self):
        steps = []
        words = ["The", "cat", "sat"]
        words_2d = [[w] for w in words]
        X = np.round(self.rng.randn(self.T, self.d), 1)

        steps.append({
            "title": "Process: Text to Vector (GQA)",
            "text": "Same as baseline embedding formulation.",
            "rationale": "GQA operates on standard geometric matrices before routing.",
            "formula": "$$X = \\text{Embed}(\\text{Tokens})$$",
            "metrics": self.build_metrics([X], 0, [], "O(T \\cdot d)", "O(T \\cdot d)", "O(0)"),
            "elements": [self.build_matrix("Tokens", words_2d), self.build_operator("→"), self.build_matrix("X", X)]
        })

        rng_gqa = np.random.RandomState(11)
        # 4 Heads of Q
        Q1, Q2, Q3, Q4 = [np.round(X @ rng_gqa.randn(self.d, self.d_k), 2) for _ in range(4)]
        # 2 Heads of K,V (Groups)
        K1, V1, K2, V2 = [np.round(X @ rng_gqa.randn(self.d, self.d_k), 2) for _ in range(4)]

        h, h_kv = 4, 2
        proj_flops = (h + 2 * h_kv) * 2 * self.T * self.d * self.d_k
        steps.append({
            "title": "Process: Grouped Projections (4 Q, 2 KV Groups)",
            "text": "Generate 4 distinct Queries, but chunk them into 2 groups. Group 1 shares K1/V1, Group 2 shares K2/V2.",
            "rationale": "GQA provides the perfect balance between Multi-Head (high quality, slow) and Multi-Query (low quality, very fast GPU inference). Used famously in Llama-2/3.",
            "formula": "$$Q_{1\\dots4}, K_{1\\dots2}, V_{1\\dots2}$$",
            "metrics": self.build_metrics([Q1, Q2, Q3, Q4, K1, V1, K2, V2], proj_flops, [K1, V1, K2, V2], "O((h+2h_{kv}) \\cdot T \\cdot d_k)", "O((h+2h_{kv}) \\cdot T \\cdot d \\cdot d_k)", "O(h_{kv} \\cdot T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Q1", Q1),
                self.build_operator("|"),
                self.build_matrix("Q2", Q2),
                self.build_operator("→ Grp 1 →"),
                self.build_matrix("K1", K1),
                self.build_matrix("V1", V1),
                self.build_operator("|||"),
                self.build_matrix("Q3", Q3),
                self.build_operator("|"),
                self.build_matrix("Q4", Q4),
                self.build_operator("→ Grp 2 →"),
                self.build_matrix("K2", K2),
                self.build_matrix("V2", V2)
            ]
        })

        S1 = np.round((Q1 @ K1.T) / np.sqrt(self.d_k), 2)
        S2 = np.round((Q2 @ K1.T) / np.sqrt(self.d_k), 2)
        S3 = np.round((Q3 @ K2.T) / np.sqrt(self.d_k), 2)
        S4 = np.round((Q4 @ K2.T) / np.sqrt(self.d_k), 2)

        A1 = np.round(self.softmax(S1), 3)
        A2 = np.round(self.softmax(S2), 3)
        A3 = np.round(self.softmax(S3), 3)
        A4 = np.round(self.softmax(S4), 3)
        attn_flops = h * (2 * self.T * self.T * self.d_k + 3 * self.T * self.T)

        steps.append({
            "title": "Process: Group-wise Scaled Softmax",
            "text": "Each query evaluates probabilities strictly against its designated Group K/V mappings.",
            "rationale": "Notice how Q1 and Q2 map against K1, but Q3 and Q4 map against K2.",
            "formula": "$$A_i = \\text{softmax}(Q_i K_{grp_i}^T / \\sqrt{d_k})$$",
            "metrics": self.build_metrics([A1, A2, A3, A4], attn_flops, [K1, V1, K2, V2], "O(h \\cdot T^2)", "O(h \\cdot T^2 \\cdot d_k)", "O(h_{kv} \\cdot T \\cdot d_k)"),
            "elements": [
                self.build_matrix("A1 (Q1×K1)", A1),
                self.build_operator("|"),
                self.build_matrix("A2 (Q2×K1)", A2),
                self.build_operator("|||"),
                self.build_matrix("A3 (Q3×K2)", A3),
                self.build_operator("|"),
                self.build_matrix("A4 (Q4×K2)", A4)
            ]
        })

        O1 = np.round(A1 @ V1, 2)
        O2 = np.round(A2 @ V1, 2)
        O3 = np.round(A3 @ V2, 2)
        O4 = np.round(A4 @ V2, 2)
        ctx_flops = h * 2 * self.T * self.T * self.d_k

        steps.append({
            "title": "Process: Group-wise Context Output",
            "text": "Multiply probabilities against the corresponding Group Value mapped matrices.",
            "rationale": "Reduces massive concatenation memory overhead while still retaining 2 complete dimensions of KV expression instead of MQA's mono-cache.",
            "formula": "$$O_i = A_i V_{grp_i}$$",
            "metrics": self.build_metrics([O1, O2, O3, O4], ctx_flops, [K1, V1, K2, V2], "O(h \\cdot T \\cdot d_k)", "O(h \\cdot T^2 \\cdot d_k)", "O(h_{kv} \\cdot T \\cdot d_k)"),
            "elements": [
                self.build_matrix("O1", O1),
                self.build_operator("|"),
                self.build_matrix("O2", O2),
                self.build_operator("|||"),
                self.build_matrix("O3", O3),
                self.build_operator("|"),
                self.build_matrix("O4", O4)
            ]
        })

        O_cat = np.concatenate((O1, O2, O3, O4), axis=1)

        steps.append({
            "title": "Process: Head Concatenation",
            "text": "Concatenate the 4 separate outputs horizontally.",
            "rationale": "Groups recombine into a standard dense architecture dimension.",
            "formula": "$$O_{cat} = [O_1 ; O_2 ; O_3 ; O_4]$$",
            "metrics": self.build_metrics([O_cat], 0, [K1, V1, K2, V2], "O(T \\cdot h \\cdot d_k)", "O(0)", "O(h_{kv} \\cdot T \\cdot d_k)"),
            "elements": [
                self.build_matrix("O1..2", np.concatenate((O1, O2), axis=1)),
                self.build_operator("concat"),
                self.build_matrix("O3..4", np.concatenate((O3, O4), axis=1)),
                self.build_operator("="),
                self.build_matrix("O_cat (3x8)", O_cat)
            ]
        })

        W_O = np.round(rng_gqa.randn(self.d_k * h, self.d), 1)
        Y = np.round(O_cat @ W_O, 2)
        up_flops = 2 * self.T * (self.d_k * h) * self.d

        steps.append({
            "title": "Process: Final Up Projection",
            "text": "Map back to residual stream dimensionality.",
            "rationale": "A linear recombination over the concatenated outputs mapping back to sequence dimension d.",
            "formula": "$$Y = O_{cat} W_O$$",
            "metrics": self.build_metrics([Y], up_flops, [K1, V1, K2, V2], "O(T \\cdot d)", "O(T \\cdot h \\cdot d_k \\cdot d)", "O(h_{kv} \\cdot T \\cdot d_k)"),
            "elements": [
                 self.build_matrix("O_cat", O_cat),
                 self.build_operator("×"),
                 self.build_matrix("W_O (8x4)", W_O),
                 self.build_operator("="),
                 self.build_matrix("Y (Output)", Y)
            ]
        })

        steps.append({
            "title": "Hardware Footprint Summary",
            "text": "Total theoretical scaling bounds for this architecture.",
            "rationale": "Parametric equations dictating resource utilization.",
            "formula": "$$\\text{Totals Breakdown}$$",
            "metrics": self.build_summary_metrics("O(h \\cdot T^2)", "O(h \\cdot T^2 \\cdot d_k)", "O(2 \\cdot h_{kv} \\cdot T \\cdot d_k)"),
            "elements": [
                 self.build_operator("Peak Memory: $$O(h \\cdot T^2)$$"),
                 self.build_operator("Total FLOPs: $$O(h \\cdot T^2 \\cdot d_k)$$"),
                 self.build_operator("Total KV Cache: $$O(2 \\cdot h_{kv} \\cdot T \\cdot d_k)$$")
            ]
        })

        return steps
