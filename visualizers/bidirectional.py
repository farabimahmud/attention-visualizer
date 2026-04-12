import numpy as np
from .base import BaseAttentionVisualizer


class BidirectionalSelfAttention(BaseAttentionVisualizer):
    def generate_steps(self):
        steps = []
        words = ["The", "cat", "sat"]
        words_2d = [[w] for w in words]
        X = np.round(self.rng.randn(self.T, self.d), 1)

        steps.append({
            "title": "Process: Text to Vector Embedding",
            "text": "Convert text tokens into continuous vector representations.",
            "rationale": "Neural networks process dense vectors, mapping semantic similarities exactly.",
            "formula": "$$X = \\text{Embed}(\\text{Tokens})$$",
            "metrics": self.build_metrics([X], 0, [], "O(T \\cdot d)", "O(T \\cdot d)", "O(0)"),
            "elements": [
                self.build_matrix("Tokens", words_2d),
                self.build_operator("→"),
                self.build_matrix("X (Embeddings)", X)
            ]
        })

        Q = np.round(X @ self.W_Q, 2)
        K = np.round(X @ self.W_K, 2)
        V = np.round(X @ self.W_V, 2)
        # FLOPs: 3 matmuls of (T,d)@(d,d_k) → 3 * 2*T*d*d_k
        proj_flops = 3 * 2 * self.T * self.d * self.d_k
        steps.append({
            "title": "Process: Down Projections (Q, K, V)",
            "text": "Identify representations for Query, Key, and Value.",
            "rationale": "Splitting embeddings decouples the search logic (Q, K) from the informational payload (V).",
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
        # FLOPs: (T,d_k)@(d_k,T) → 2*T*T*d_k
        score_flops = 2 * self.T * self.T * self.d_k
        steps.append({
            "title": "Process: Attention Scores (Dot Product)",
            "text": "Measure how much each token attends to others.",
            "rationale": "Calculates exact pairwise relevance between all tokens.",
            "formula": "$$S = Q K^T$$",
            "metrics": self.build_metrics([scores], score_flops, [K, V], "O(T^2)", "O(T^2 \\cdot d_k)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Q", Q),
                self.build_operator("×"),
                self.build_matrix("K^T", K.T),
                self.build_operator("="),
                self.build_matrix("Scores", scores)
            ]
        })

        scaled_scores = np.round(scores / np.sqrt(self.d_k), 2)
        steps.append({
            "title": "Process: Scale Scores",
            "text": "Divide scores by the square root of the head dimension.",
            "rationale": "Prevents vanishing gradients when dot products grow extremely large.",
            "formula": "$$S_{scaled} = \\frac{S}{\\sqrt{d_k}}$$",
            "metrics": self.build_metrics([scaled_scores], self.T * self.T, [K, V], "O(T^2)", "O(T^2)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Scores", scores),
                self.build_operator("÷"),
                self.build_operator(f"√{self.d_k}"),
                self.build_operator("="),
                self.build_matrix("Scaled", scaled_scores)
            ]
        })

        attn_weights = np.round(self.softmax(scaled_scores), 3)
        steps.append({
            "title": "Process: Softmax (Attention Weights)",
            "text": "Convert scaled scores to probabilities.",
            "rationale": "Transforms scores into a normalized weighted average (summing exactly to 1).",
            "formula": "$$A = \\text{softmax}(S_{scaled})$$",
            "metrics": self.build_metrics([attn_weights], 3 * self.T * self.T, [K, V], "O(T^2)", "O(T^2)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("Scaled", scaled_scores),
                self.build_operator("→"),
                self.build_operator("softmax"),
                self.build_operator("="),
                self.build_matrix("A (Weights)", attn_weights)
            ]
        })

        output = np.round(attn_weights @ V, 2)
        # FLOPs: (T,T)@(T,d_k) → 2*T*T*d_k
        steps.append({
            "title": "Process: Context Vector (Attention Output)",
            "text": "Multiply probabilities by Values.",
            "rationale": "Constructs the final mixed representations containing context.",
            "formula": "$$O = A V$$",
            "metrics": self.build_metrics([output], 2 * self.T * self.T * self.d_k, [K, V], "O(T \\cdot d_k)", "O(T^2 \\cdot d_k)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("A", attn_weights),
                self.build_operator("×"),
                self.build_matrix("V", V),
                self.build_operator("="),
                self.build_matrix("O (Context)", output)
            ]
        })

        final_out = np.round(output @ self.W_O, 2)
        # FLOPs: (T,d_k)@(d_k,d) → 2*T*d_k*d
        steps.append({
            "title": "Process: Up Projection",
            "text": "Project context vector back to the original dimension.",
            "rationale": "Maps the localized subspace features safely back into the residual stream.",
            "formula": "$$Y = O W_O$$",
            "metrics": self.build_metrics([final_out], 2 * self.T * self.d_k * self.d, [K, V], "O(T \\cdot d)", "O(T \\cdot d_k \\cdot d)", "O(T \\cdot d_k)"),
            "elements": [
                self.build_matrix("O", output),
                self.build_operator("×"),
                self.build_matrix("W_O", self.W_O),
                self.build_operator("="),
                self.build_matrix("Y (Output)", final_out)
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
