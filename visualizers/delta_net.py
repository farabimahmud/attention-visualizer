import numpy as np
from .base import BaseAttentionVisualizer


class DeltaNet(BaseAttentionVisualizer):
    """DeltaNet / KDA: linear recurrent attention with a rolling hidden state."""

    def __init__(self, T: int = 2, d: int = 4, d_k: int = 2) -> None:
        # DeltaNet uses T=2 to rigorously trace RNN logic
        super().__init__(T=T, d=d, d_k=d_k)

    def generate_steps(self):
        steps = []
        words = ["The", "cat"]  # Keep T=2 to rigorously trace RNN logic
        words_2d = [[w] for w in words]
        X = np.round(self.rng.randn(self.T, self.d), 1)

        steps.append({
            "title": "Process: Initialization (Linear Recurrent Attention)",
            "text": "DeltaNet / KDA completely abandons the massive N x N attention matrix. We will process standard embeddings sequentially.",
            "rationale": "By relying on a rolling hidden state (like an RNN/SSM), long-range generation context speed becomes constant O(1) instead of quadratic.",
            "formula": "$$t=0, S_0 = 0$$",
            "metrics": self.build_metrics([X], 0, [], "O(d_k^2)", "O(T \\cdot d_k^2)", "O(d_k^2)"),
            "elements": [self.build_matrix("Tokens (T=2)", words_2d), self.build_operator("→"), self.build_matrix("X", X)]
        })

        Q = np.round(X @ self.W_Q, 2)
        K = np.round(X @ self.W_K, 2)
        V = np.round(X @ self.W_V, 2)

        # Time step 1
        q1, k1, v1 = Q[0:1], K[0:1], V[0:1]  # shape (1, 2)
        S_0 = np.zeros((self.d_k, self.d_k))   # hidden state is d_k x d_k

        S_1 = np.round(S_0 + k1.T @ v1, 2)
        O_1 = np.round(q1 @ S_1, 2)
        # FLOPs: outer product d_k*d_k + matmul 1*d_k*d_k
        step1_flops = self.d_k * self.d_k + self.d_k * self.d_k

        steps.append({
            "title": "Process: Time Step 1 (Update & Retrieve)",
            "text": "Token 1 computes its K and V and updates the 'Hidden State' Memory matrix S. Then Q reads from it.",
            "rationale": "No softmax operations involved! The memory is mapped linearly via mathematical outer products.",
            "formula": "$$S_1 = S_0 + K_1^T V_1, O_1 = Q_1 S_1$$",
            "metrics": self.build_metrics([S_1, O_1], step1_flops, [S_1], "O(d_k^2)", "O(d_k^2)", "O(d_k^2)"),
            "elements": [
                self.build_matrix("k_1^T", k1.T),
                self.build_operator("⊗"),
                self.build_matrix("v_1", v1),
                self.build_operator("+ S_0 →"),
                self.build_matrix("S_1 (Hidden Memory)", S_1),
                self.build_operator("|||"),
                self.build_matrix("q_1", q1),
                self.build_operator("×"),
                self.build_matrix("S_1", S_1),
                self.build_operator("="),
                self.build_matrix("o_1", O_1)
            ]
        })

        # Time step 2
        q2, k2, v2 = Q[1:2], K[1:2], V[1:2]

        # S_2 = gamma * S_1 + k2.T @ v2
        gamma = 0.9  # decay
        S_2 = np.round(gamma * S_1 + k2.T @ v2, 2)
        O_2 = np.round(q2 @ S_2, 2)
        step2_flops = self.d_k * self.d_k * 2 + self.d_k * self.d_k

        steps.append({
            "title": "Process: Time Step 2 (Decay & Update)",
            "text": "For Token 2, the old memory S_1 is decayed (multiplied by gamma), and the new token's KV outer product is accumulated.",
            "rationale": "Memory naturally forgets older information progressively (functioning like a gated RNN), partially replacing the need for explicit positional embeddings.",
            "formula": "$$S_2 = \\gamma S_1 + K_2^T V_2$$",
            "metrics": self.build_metrics([S_2], step2_flops, [S_2], "O(d_k^2)", "O(d_k^2)", "O(d_k^2)"),
            "elements": [
                self.build_operator("0.9 ×"),
                self.build_matrix("S_1", S_1),
                self.build_operator("+"),
                self.build_matrix("k_2^T⊗v_2", np.round(k2.T @ v2, 2)),
                self.build_operator("="),
                self.build_matrix("S_2 (Updated Memory)", S_2)
            ]
        })

        steps.append({
            "title": "Process: Final Context Retrieval",
            "text": "Token 2 queries the newly updated aggregate memory state S_2.",
            "rationale": "Because the memory linearly absorbed everything before it natively, the output instantly knows about the past without ever needing an intense O(N^2) Softmax recalculation step.",
            "formula": "$$O_2 = Q_2 S_2$$",
            "metrics": self.build_metrics([O_2], self.d_k * self.d_k, [S_2], "O(d_k^2)", "O(d_k^2)", "O(d_k^2)"),
            "elements": [
                self.build_matrix("q_2", q2),
                self.build_operator("×"),
                self.build_matrix("S_2", S_2),
                self.build_operator("="),
                self.build_matrix("o_2", O_2)
            ]
        })

        W_O = np.round(self.rng.randn(self.d_k, self.d), 1)
        y_2 = np.round(O_2 @ W_O, 2)
        up_flops = 2 * self.d_k * self.d

        steps.append({
            "title": "Process: Linear Up Projection",
            "text": "Map the recurrently retrieved token back up to standard residual dimensionality.",
            "rationale": "A linear recombination step mapping the constant-sized hidden recurrent features back to standard representations.",
            "formula": "$$y_2 = o_2 W_O$$",
            "metrics": self.build_metrics([y_2], up_flops, [S_2], "O(d_k \\cdot d)", "O(d_k \\cdot d)", "O(d_k^2)"),
            "elements": [
                 self.build_matrix("o_2", O_2),
                 self.build_operator("×"),
                 self.build_matrix("W_O", W_O),
                 self.build_operator("="),
                 self.build_matrix("y_2 (Output)", y_2)
            ]
        })

        steps.append({
            "title": "Hardware Footprint Summary",
            "text": "Total theoretical scaling bounds for this architecture.",
            "rationale": "Parametric equations dictating resource utilization.",
            "formula": "$$\\text{Totals Breakdown}$$",
            "metrics": self.build_summary_metrics("O(d_k^2)", "O(T \\cdot d_k^2)", "O(d_k^2)"),
            "elements": [
                 self.build_operator("Peak Memory: $$O(d_k^2)$$"),
                 self.build_operator("Total FLOPs: $$O(T \\cdot d_k^2)$$"),
                 self.build_operator("Total KV Cache: $$O(d_k^2)$$")
            ]
        })

        return steps
