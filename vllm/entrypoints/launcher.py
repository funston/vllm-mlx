"""vLLM launcher compatibility stub for vllm-mlx."""

async def serve_http(*args, **kwargs):
    """Stub: Not implemented for vllm-mlx."""
    raise NotImplementedError(
        "serve_http not implemented for vllm-mlx. "
        "Use 'python -m vllm_mlx.server' to run the server as a subprocess."
    )
