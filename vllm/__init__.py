"""
vLLM compatibility wrapper for vllm-mlx.

This module provides a vLLM-compatible API surface that routes to vllm_mlx.
This allows ScalarLM to use the same imports for both standard vLLM and vllm-mlx.
"""

# Re-export from vllm_mlx
from vllm_mlx import *

__version__ = "mlx-compat"
