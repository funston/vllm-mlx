"""
vLLM compatibility wrapper for vllm-mlx.

This module provides a vLLM-compatible API surface that routes to vllm_mlx.
This allows ScalarLM to use the same imports for both standard vLLM and vllm-mlx.

Note: Only import what's needed to avoid pulling in heavy dependencies.
"""

__version__ = "mlx-compat"

# Lazy import - only load vllm_mlx modules when actually used
def __getattr__(name):
    """Lazy import from vllm_mlx."""
    import vllm_mlx
    return getattr(vllm_mlx, name)
