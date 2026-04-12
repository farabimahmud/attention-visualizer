"""Base class for all attention mechanism visualizers.

Provides shared utilities for matrix construction, softmax computation,
metrics generation, and deterministic random number generation.

Step JSON Contract:
    Each step returned by generate_steps() must be a dict with:
    - title (str): Short step heading
    - text  (str): Explanatory description
    - rationale (str): Why this step matters pedagogically
    - formula (str): LaTeX formula string (use \\\\( ... \\\\) delimiters)
    - metrics (dict): Output of build_metrics()
    - elements (list[dict]): List of matrix/operator dicts from build_matrix/build_operator
"""

from typing import Any

import numpy as np


class BaseAttentionVisualizer:
    """Abstract base for generating step-by-step attention visualizations."""

    def __init__(self, T: int = 3, d: int = 4, d_k: int = 2) -> None:
        self.T = T
        self.d = d
        self.d_k = d_k
        # Instance-level RNG — never touches the global np.random state
        self.rng = np.random.RandomState(42)
        # Shared projection weights for baseline attention layers
        self.W_Q = np.round(self.rng.randn(d, d_k), 1)
        self.W_K = np.round(self.rng.randn(d, d_k), 1)
        self.W_V = np.round(self.rng.randn(d, d_k), 1)
        self.W_O = np.round(self.rng.randn(d_k, d), 1)

    def softmax(self, x: np.ndarray) -> np.ndarray:
        """Numerically stable softmax along the last axis."""
        e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return e_x / e_x.sum(axis=-1, keepdims=True)

    def build_matrix(self, label: str, data: Any) -> dict:
        """Build a matrix element for the visualization canvas."""
        data = np.array(data)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        return {"type": "matrix", "label": label, "data": data.tolist()}

    def build_operator(self, value: str) -> dict:
        """Build an operator element (×, →, =, etc.) for the canvas."""
        return {"type": "operator", "value": value}

    def build_metrics(
        self,
        mem_arrays: list[np.ndarray],
        flop_count: int,
        kv_arrays: list[np.ndarray],
        mem_eq: str,
        flops_eq: str,
        kv_eq: str,
    ) -> dict:
        """Compute real metric values from actual arrays instead of hardcoding.

        Args:
            mem_arrays: Arrays whose total element count represents step memory.
            flop_count: Estimated FLOPs for this step's computation.
            kv_arrays: Arrays contributing to KV cache at this step.
            mem_eq: LaTeX string for the parametric memory complexity.
            flops_eq: LaTeX string for the parametric compute complexity.
            kv_eq: LaTeX string for the parametric KV cache complexity.
        """
        mem_val = sum(np.asarray(a).size for a in mem_arrays) if mem_arrays else 0
        kv_val = sum(np.asarray(a).size for a in kv_arrays) if kv_arrays else 0
        return {
            "memory": {"val": mem_val, "eq": mem_eq},
            "compute": {"val": flop_count, "eq": flops_eq},
            "kv_cache": {"val": kv_val, "eq": kv_eq},
        }

    def build_summary_metrics(
        self, mem_eq: str, flops_eq: str, kv_eq: str
    ) -> dict:
        """Build the final summary step metrics with string labels."""
        return {
            "memory": {"val": "Peak", "eq": mem_eq},
            "compute": {"val": "Total", "eq": flops_eq},
            "kv_cache": {"val": "Total", "eq": kv_eq},
        }

    def generate_steps(self) -> list[dict]:
        """Generate the ordered list of visualization steps. Must be overridden."""
        raise NotImplementedError
