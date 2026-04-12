import numpy as np
from .base import BaseAttentionVisualizer


class DeepSeekMLA(BaseAttentionVisualizer):
    """DeepSeek Multi-head Latent Attention: compressed KV cache via bottleneck."""

    def generate_steps(self):
        steps = []
        words = ["The", "cat", "sat"]
        words_2d = [[w] for w in words]
        X = np.round(self.rng.randn(self.T, self.d), 1)

        steps.append({
            "title": "Process: Text to Vector (DeepSeek MLA)",
            "text": "Standard initial mapping.",
            "rationale": "Inputs flow standard into the latent down-projection.",
            "formula": "$$X = \\text{Embed}(\\text{Tokens})$$",
            "metrics": self.build_metrics([X], 0, [], "O(T \\cdot d)", "O(T \\cdot d)", "O(0)"),
            "elements": [self.build_matrix("Tokens", words_2d), self.build_operator("→"), self.build_matrix("X", X)]
        })

        # Down projection to bottleneck c_KV (dimension 2 for extreme compression)
        d_c = 2
        rng_mla = np.random.RandomState(33)
        W_DKV = np.round(rng_mla.randn(self.d, d_c), 1)
        C_KV = np.round(X @ W_DKV, 2)
        down_flops = 2 * self.T * self.d * d_c

        steps.append({
            "title": "Process: KV Cache Latent Compression (Bottleneck)",
            "text": "DeepSeek V2/V3 drastically compresses the massive embeddings into a tiny latent vector 'c_KV'.",
            "rationale": "Instead of storing giant K and V matrices in GPU HBM for every token, MLA mathematically requires you to store only this tiny compressed vector.",
            "formula": "$$c^{KV} = X W_{DKV}$$",
            "metrics": self.build_metrics([C_KV], down_flops, [C_KV], "O(T \\cdot d_c)", "O(T \\cdot d \\cdot d_c)", "O(T \\cdot d_c)"),
            "elements": [
                self.build_matrix("X", X),
                self.build_operator("×"),
                self.build_matrix("W_DKV (Down-Proj)", W_DKV),
                self.build_operator("="),
                self.build_matrix("c^{KV} (Compressed Cache)", C_KV)
            ]
        })

        # Up projection
        W_UK = np.round(rng_mla.randn(d_c, self.d_k), 1)
        W_UV = np.round(rng_mla.randn(d_c, self.d_k), 1)

        K_c = np.round(C_KV @ W_UK, 2)
        V_c = np.round(C_KV @ W_UV, 2)
        Q = np.round(X @ self.W_Q, 2)  # Standard Q
        up_flops = 2 * self.T * d_c * self.d_k * 2 + 2 * self.T * self.d * self.d_k

        steps.append({
            "title": "Process: Latent Expansion & Query Mapping",
            "text": "During attention computation, the tiny latent cache c_KV is instantly up-projected back into standard K and V dimensional subspace representations.",
            "rationale": "Saves massive memory at the cost of a slightly larger compute footprint during the decode phase (which is fundamentally memory-bandwidth bound anyway).",
            "formula": "$$K = c^{KV} W_{UK}, V = c^{KV} W_{UV}$$",
            "metrics": self.build_metrics([Q, K_c, V_c], up_flops, [C_KV], "O(T \\cdot d_k)", "O(T \\cdot d_c \\cdot d_k)", "O(T \\cdot d_c)"),
            "elements": [
                self.build_matrix("Q (Normal)", Q),
                self.build_operator("||"),
                self.build_matrix("c^{KV} (Cache)", C_KV),
                self.build_operator("→ Up-Project →"),
                self.build_matrix("K_c", K_c),
                self.build_matrix("V_c", V_c)
            ]
        })

        S = np.round((Q @ K_c.T) / np.sqrt(self.d_k), 2)
        A = np.round(self.softmax(S), 3)
        score_flops = 2 * self.T * self.T * self.d_k + 3 * self.T * self.T

        steps.append({
            "title": "Process: Decoupled Scoring",
            "text": "Calculate scores using the successfully expanded latent keys.",
            "rationale": "In full DeepSeek MLA this is combined with decoupled Rotary Position Embeddings (RoPE) merged physically into the score derivation.",
            "formula": "$$A = \\text{softmax}(Q K_c^T)$$",
            "metrics": self.build_metrics([A], score_flops, [C_KV], "O(T^2)", "O(T^2 \\cdot d_k)", "O(T \\cdot d_c)"),
            "elements": [
                self.build_matrix("Q", Q),
                self.build_operator("×"),
                self.build_matrix("K_c^T", K_c.T),
                self.build_operator("="),
                self.build_matrix("A (Weights)", A)
            ]
        })

        O = np.round(A @ V_c, 2)
        final_out = np.round(O @ self.W_O, 2)
        ctx_flops = 2 * self.T * self.T * self.d_k

        steps.append({
            "title": "Process: Output Construction",
            "text": "Extract specific contexts using expanded latent values.",
            "rationale": "Achieves standard transformer performance but with a fractional caching memory footprint during long-context inference.",
            "formula": "$$O = A V_c$$",
            "metrics": self.build_metrics([O], ctx_flops, [C_KV], "O(T \\cdot d_k)", "O(T^2 \\cdot d_k)", "O(T \\cdot d_c)"),
            "elements": [
                self.build_matrix("A", A),
                self.build_operator("×"),
                self.build_matrix("V_c", V_c),
                self.build_operator("="),
                self.build_matrix("Output", O)
            ]
        })

        out_flops = 2 * self.T * self.d_k * self.d
        steps.append({
            "title": "Process: Final Up Projection",
            "text": "Map back to residual stream dimensionality.",
            "rationale": "A linear recombination over the contextualized outputs mapping back to sequence dimension d.",
            "formula": "$$Y = O W_O$$",
            "metrics": self.build_metrics([final_out], out_flops, [C_KV], "O(T \\cdot d)", "O(T \\cdot d_k \\cdot d)", "O(T \\cdot d_c)"),
            "elements": [
                 self.build_matrix("O", O),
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
            "metrics": self.build_summary_metrics("O(T \\cdot d)", "O(T^2 \\cdot d_k)", "O(T \\cdot d_c)"),
            "elements": [
                 self.build_operator("Peak Memory: $$O(T \\cdot d)$$"),
                 self.build_operator("Total FLOPs: $$O(T^2 \\cdot d_k)$$"),
                 self.build_operator("Total KV Cache: $$O(T \\cdot d_c)$$")
            ]
        })

        return steps
