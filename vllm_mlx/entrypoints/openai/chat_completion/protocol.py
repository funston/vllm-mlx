"""Protocol definitions for chat completion endpoints.

Re-exports ChatCompletionRequest from api.models to provide vLLM-compatible import paths.
"""

from vllm_mlx.api.models import ChatCompletionRequest, ChatCompletionResponse

__all__ = ["ChatCompletionRequest", "ChatCompletionResponse"]
