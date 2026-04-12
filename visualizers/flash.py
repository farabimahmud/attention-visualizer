import numpy as np
from .base import BaseAttentionVisualizer


class FlashAttention(BaseAttentionVisualizer):
    """Flash Attention: tiled computation to minimize HBM ↔ SRAM transfers."""

    def __init__(self, T: int = 4, d: int = 4, d_k: int = 2) -> None:
        # Flash uses T=4 for demonstrating block-size=2 tiling
        super().__init__(T=T, d=d, d_k=d_k)

    def generate_steps(self):
        steps = []
        words = ["The", "cat", "sat", "mat"]  # T=4 for demonstrating blocks of 2
        words_2d = [[w] for w in words]
        B_r, B_c = 2, 2  # block sizes

        X = np.round(self.rng.randn(self.T, self.d), 1)

        steps.append({
            "title": "Process: Initialization (Flash Attention Block Size = 2)",
            "text": "Instead of loading N x N sequences into limited GPU SRAM, Flash Attention iteratively loads sequential blocks into fast memory.",
            "rationale": "GPU SRAM is incredibly fast but tiny. HBM is huge but slow. Flash Attention computes EXACT attention without ever materializing the massive full O(N^2) scores matrix in slow memory.",
            "formula": "$$\\text{SRAM Blocks of size } B_c=2, B_r=2$$",
            "metrics": self.build_metrics([X], 0, [], "O(B_r \\times B_c)", "O(B_r \\cdot B_c \\cdot d_k)", "O(0)"),
            "elements": [
                self.build_matrix("Tokens (T=4)", words_2d),
                self.build_operator("→"),
                self.build_matrix("X (4x4)", X)
            ]
        })

        Q = np.round(X @ self.W_Q, 2)
        K = np.round(X @ self.W_K, 2)
        V = np.round(X @ self.W_V, 2)

        Q_blk1 = Q[0:2]  # Block i=0 (Tokens 1-2)
        K_blk1 = K[0:2]  # Block j=0 (Tokens 1-2)
        V_blk1 = V[0:2]

        S_blk = np.round(Q_blk1 @ K_blk1.T / np.sqrt(self.d_k), 2)
        m_i = np.max(S_blk, axis=1, keepdims=True)
        P_blk = np.exp(S_blk - m_i)
        l_i = np.sum(P_blk, axis=1, keepdims=True)
        O_blk = P_blk @ V_blk1
        blk_flops = 2 * B_r * B_c * self.d_k + 3 * B_r * B_c

        steps.append({
            "title": "Process: Outer Loop Q1 & Inner Loop K1,V1",
            "text": "Load first 2 rows of Q and dot against first 2 rows of K. Calculate local Maxwell (m) and Exponential Normalizer (l).",
            "rationale": "Compute partial probability scores entirely safely within the borders of extremely fast localized SRAM.",
            "formula": "$$S_{block} = Q_1 K_1^T, m_{new} = \\max(S), l_{new} = \\sum e^{S-m}$$",
            "metrics": self.build_metrics([S_blk, m_i, l_i], blk_flops, [], "O(B_r \\times B_c)", "O(B_r \\cdot B_c \\cdot d_k)", "O(0)"),
            "elements": [
                self.build_matrix("Q (Rows 1-2)", Q_blk1),
                self.build_operator("×"),
                self.build_matrix("K1^T", K_blk1.T),
                self.build_operator("="),
                self.build_matrix("S_block (2x2)", S_blk),
                self.build_operator("→"),
                self.build_matrix("m_1 (max tracker)", np.round(m_i, 2)),
                self.build_matrix("l_1 (sum tracker)", np.round(l_i, 2))
            ]
        })

        K_blk2 = K[2:4]  # Block j=1 (Tokens 3-4)
        V_blk2 = V[2:4]

        S_blk2 = np.round(Q_blk1 @ K_blk2.T / np.sqrt(self.d_k), 2)
        m_old = m_i
        l_old = l_i
        O_old = O_blk

        m_new = np.maximum(m_old, np.max(S_blk2, axis=1, keepdims=True))
        P_blk2 = np.exp(S_blk2 - m_new)

        l_new = np.exp(m_old - m_new) * l_old + np.sum(P_blk2, axis=1, keepdims=True)
        O_new = np.exp(m_old - m_new) * O_old + P_blk2 @ V_blk2
        update_flops = 2 * B_r * B_c * self.d_k + 5 * B_r * B_c

        steps.append({
            "title": "Process: Inner Loop (K2, V2) - Dynamic Tiling Update",
            "text": "Dot Q1 against the NEXT block (K2). Crucially, recursively rescale the running max and sum equations with the new data.",
            "rationale": "By algebraically rescaling the 'old' sums with the 'new' maximum value found in memory, Flash Attention reconstructs the exact global Softmax piecemeal!",
            "formula": "$$O_{new} = e^{m_{old}-m_{new}}O_{old} + e^{S-m_{new}}V_2$$",
            "metrics": self.build_metrics([S_blk2, m_new, l_new, O_new], update_flops, [], "O(B_r \\times B_c)", "O(B_r \\cdot B_c \\cdot d_k)", "O(0)"),
            "elements": [
                self.build_matrix("S_block2", S_blk2),
                self.build_operator("→"),
                self.build_matrix("Updated m_new", np.round(m_new, 2)),
                self.build_matrix("Updated l_new", np.round(l_new, 2)),
                self.build_operator("→"),
                self.build_matrix("Accumulated O", np.round(O_new, 2))
            ]
        })

        O_final = np.round(O_new / l_new, 2)

        steps.append({
            "title": "Process: Final HBM Write-Back Division",
            "text": "Divide the accumulated Output block by the fully accumulated 'l' sum block, and write the final output to slow HBM memory.",
            "rationale": "This finalizer step guarantees the fractional results are mathematically perfectly equal to the un-tiled, massive baseline computation block.",
            "formula": "$$O_{final} = O_{acc} / l_{acc}$$",
            "metrics": self.build_metrics([O_final], B_r * self.d_k, [], "O(B_r \\cdot d_k)", "O(B_r \\cdot d_k)", "O(0)"),
            "elements": [
                self.build_matrix("Accumulated O_new", np.round(O_new, 2)),
                self.build_operator("÷"),
                self.build_matrix("Updated l_new", np.round(l_new, 2)),
                self.build_operator("="),
                self.build_matrix("Final O1 (Tokens 1-2)", O_final)
            ]
        })

        W_O = np.round(self.rng.randn(self.d_k, self.d), 1)
        Y_block = np.round(O_final @ W_O, 2)
        up_flops = 2 * B_r * self.d_k * self.d

        steps.append({
            "title": "Process: Block Up Projection",
            "text": "Project the successfully computed block back to the hidden dimension before writing it directly to slow High Bandwidth Memory (HBM).",
            "rationale": "FlashAttention fuses the Softmax evaluation with the Up-Projection write-back simultaneously to avoid memory round-trips.",
            "formula": "$$Y_{block} = O_{final} W_O$$",
            "metrics": self.build_metrics([Y_block], up_flops, [], "O(B_r \\cdot d)", "O(B_r \\cdot d_k \\cdot d)", "O(0)"),
            "elements": [
                self.build_matrix("O_final", O_final),
                self.build_operator("×"),
                self.build_matrix("W_O", W_O),
                self.build_operator("="),
                self.build_matrix("Y_block", Y_block)
            ]
        })

        steps.append({
            "title": "Hardware Footprint Summary",
            "text": "Total theoretical scaling bounds for this architecture.",
            "rationale": "Parametric equations dictating resource utilization.",
            "formula": "$$\\text{Totals Breakdown}$$",
            "metrics": self.build_summary_metrics("O(B_r \\cdot d)", "O(T^2 \\cdot d_k)", "O(T \\cdot d_k)"),
            "elements": [
                 self.build_operator("Peak Memory: $$O(B_r \\cdot d)$$"),
                 self.build_operator("Total FLOPs: $$O(T^2 \\cdot d_k)$$"),
                 self.build_operator("Total KV Cache: $$O(T \\cdot d_k)$$")
            ]
        })

        return steps
