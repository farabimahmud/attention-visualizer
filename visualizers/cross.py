import numpy as np
from .base import BaseAttentionVisualizer


class CrossAttention(BaseAttentionVisualizer):
    """Cross-attention between two distinct sequences (e.g. encoder-decoder)."""

    def generate_steps(self):
        steps = []
        words_dec = ["The", "cat"]       # Decoder T=2
        words_enc = ["Le", "chat", "est"]  # Encoder Context T=3
        T_dec, T_enc = 2, 3

        X_dec = np.round(self.rng.randn(T_dec, self.d), 1)
        X_enc = np.round(self.rng.randn(T_enc, self.d), 1)

        steps.append({
            "title": "Process: Split Modality Inputs",
            "text": "Cross attention involves two distinct sequences (e.g. English Decoder asking questions to French Encoder).",
            "rationale": "Architectures like Transformer Decoders need a way to fetch outside context seamlessly.",
            "formula": "$$X_{dec}, X_{enc}$$",
            "metrics": self.build_metrics([X_dec, X_enc], 0, [], "O((T_{dec}+T_{enc}) \\cdot d)", "O(T_{enc} \\cdot T_{dec} \\cdot d)", "O(T_{enc} \\cdot d)"),
            "elements": [
                self.build_matrix("Dec (Query)", [[w] for w in words_dec]),
                self.build_operator("|"),
                self.build_matrix("Enc (Context)", [[w] for w in words_enc])
            ]
        })

        Q = np.round(X_dec @ self.W_Q, 2)
        K = np.round(X_enc @ self.W_K, 2)
        V = np.round(X_enc @ self.W_V, 2)
        proj_flops = 2 * T_dec * self.d * self.d_k + 2 * 2 * T_enc * self.d * self.d_k

        steps.append({
            "title": "Process: Asymmetric Projections",
            "text": "Query comes from Decoder. Keys and Values come from Encoder.",
            "rationale": "The Decoder asks 'What should I translate?' while Encoder provides the dictionary 'Here is what I have'.",
            "formula": "$$Q=X_{dec} W_Q , K=X_{enc} W_K$$",
            "metrics": self.build_metrics([Q, K, V], proj_flops, [K, V], "O(T_{dec} \\cdot d_k)", "O((T_{dec}+T_{enc}) \\cdot d \\cdot d_k)", "O(T_{enc} \\cdot d_k)"),
            "elements": [
                self.build_matrix("Q (2x2)", Q),
                self.build_operator(","),
                self.build_matrix("K (3x2)", K),
                self.build_operator(","),
                self.build_matrix("V (3x2)", V)
            ]
        })

        scores = np.round(Q @ K.T, 2)   # (2x2) @ (2x3) = (2x3)
        scaled_scores = np.round(scores / np.sqrt(self.d_k), 2)
        attn_weights = np.round(self.softmax(scaled_scores), 3)
        score_flops = 2 * T_dec * T_enc * self.d_k + T_dec * T_enc + 3 * T_dec * T_enc

        steps.append({
            "title": "Process: Cross-Attention Alignment",
            "text": "Scores represent how much the English words attend to the French words.",
            "rationale": "This forms an alignment matrix dictating translation focus dynamically.",
            "formula": "$$A = \\text{softmax}(Q K^T / \\sqrt{d_k})$$",
            "metrics": self.build_metrics([attn_weights], score_flops, [K, V], "O(T_{dec} \\times T_{enc})", "O(T_{dec} \\cdot T_{enc} \\cdot d_k)", "O(T_{enc} \\cdot d_k)"),
            "elements": [
                self.build_matrix("Q", Q),
                self.build_operator("×"),
                self.build_matrix("K^T", K.T),
                self.build_operator("→"),
                self.build_operator("softmax"),
                self.build_matrix("A (2x3)", attn_weights)
            ]
        })

        output = np.round(attn_weights @ V, 2)   # (2x3) @ (3x2) = (2x2)
        final_out = np.round(output @ self.W_O, 2)
        ctx_flops = 2 * T_dec * T_enc * self.d_k + 2 * T_dec * self.d_k * self.d

        steps.append({
            "title": "Process: Context Absorption",
            "text": "The decoder absorbs the weighted encoder values safely.",
            "rationale": "The output maintains exactly the Decoder's dimensional sequence, enriched.",
            "formula": "$$Y = (A V) W_O$$",
            "metrics": self.build_metrics([final_out], ctx_flops, [K, V], "O(T_{dec} \\cdot d)", "O(T_{dec} \\cdot T_{enc} \\cdot d_k)", "O(T_{enc} \\cdot d_k)"),
            "elements": [
                self.build_matrix("A", attn_weights),
                self.build_operator("×"),
                self.build_matrix("V", V),
                self.build_operator("="),
                self.build_matrix("Output (2x4)", final_out)
            ]
        })

        steps.append({
            "title": "Hardware Footprint Summary",
            "text": "Total theoretical scaling bounds for this architecture.",
            "rationale": "Parametric equations dictating resource utilization.",
            "formula": "$$\\text{Totals Breakdown}$$",
            "metrics": self.build_summary_metrics("O(T_{enc} \\times T_{dec})", "O(T_{enc} \\cdot T_{dec} \\cdot d)", "O(T_{enc} \\cdot d)"),
            "elements": [
                self.build_operator("Peak Memory: $$O(T_{enc} \\times T_{dec})$$"),
                self.build_operator("Total FLOPs: $$O(T_{enc} \\cdot T_{dec} \\cdot d)$$"),
                self.build_operator("Total KV Cache: $$O(T_{enc} \\cdot d)$$")
            ]
        })

        return steps
