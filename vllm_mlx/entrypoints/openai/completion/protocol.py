"""Protocol definitions for completion endpoints.

Re-exports CompletionRequest from api.models to provide vLLM-compatible import paths.
"""

from vllm_mlx.api.models import CompletionRequest, CompletionResponse

__all__ = ["CompletionRequest", "CompletionResponse"]
