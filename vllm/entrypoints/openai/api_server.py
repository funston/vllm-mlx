"""
vLLM API server compatibility stubs for vllm-mlx.

Note: vllm-mlx uses a different server architecture (vllm_mlx.server).
These are stub implementations to satisfy import requirements.
ScalarLM runs vllm-mlx as a subprocess, so these functions are not called.
"""

def build_app(*args, **kwargs):
    """Stub: Not implemented for vllm-mlx."""
    raise NotImplementedError(
        "build_app not implemented for vllm-mlx. "
        "Use 'python -m vllm_mlx.server' to run the server as a subprocess."
    )

def decorate_logs(*args, **kwargs):
    """Stub: Not implemented for vllm-mlx."""
    pass

def init_app_state(*args, **kwargs):
    """Stub: Not implemented for vllm-mlx."""
    raise NotImplementedError(
        "init_app_state not implemented for vllm-mlx. "
        "Use 'python -m vllm_mlx.server' to run the server as a subprocess."
    )

def setup_server(*args, **kwargs):
    """Stub: Not implemented for vllm-mlx."""
    raise NotImplementedError(
        "setup_server not implemented for vllm-mlx. "
        "Use 'python -m vllm_mlx.server' to run the server as a subprocess."
    )

def load_log_config(*args, **kwargs):
    """Stub: Not implemented for vllm-mlx."""
    return None

def build_async_engine_client(*args, **kwargs):
    """Stub: Not implemented for vllm-mlx."""
    raise NotImplementedError(
        "build_async_engine_client not implemented for vllm-mlx. "
        "Use 'python -m vllm_mlx.server' to run the server as a subprocess."
    )
