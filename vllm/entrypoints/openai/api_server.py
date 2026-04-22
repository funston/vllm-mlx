"""
vLLM-compatible API server for vllm-mlx.

This module wraps vllm_mlx to provide vLLM's API surface, allowing ScalarLM
to use the same code for both standard vLLM and vllm-mlx.
"""

from vllm_mlx.server import app as mlx_app, load_model
from contextlib import asynccontextmanager
import socket

def build_app(args):
    """
    Build and return FastAPI app with model loaded.

    This matches vLLM's build_app() signature but uses vllm_mlx internally.
    """
    # Pre-load model using vllm_mlx's load_model
    load_model(
        model_name=args.model,
        use_batching=getattr(args, 'continuous_batching', False),
        max_tokens=getattr(args, 'max_model_len', 32768),
    )

    # Return vllm_mlx's FastAPI app (already configured with all routes)
    return mlx_app

async def init_app_state(engine_client, app_state, args):
    """
    Initialize app state.

    For vllm_mlx, engine initialization is handled in load_model() and
    the lifespan context manager. This is a no-op to match vLLM's API.
    """
    pass

def setup_server(args):
    """
    Setup server socket for binding.

    Creates and configures a socket for the HTTP server.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, args.port))
    sock.listen(128)
    listen_address = f"{args.host}:{args.port}"
    return listen_address, sock

def decorate_logs(prefix):
    """
    Decorate logs with prefix.

    No-op for vllm_mlx (not needed).
    """
    pass

def load_log_config(log_config_file):
    """
    Load logging configuration.

    No-op for vllm_mlx - returns None to indicate no custom config.
    """
    return None

@asynccontextmanager
async def build_async_engine_client(args, client_config=None):
    """
    Build async engine client context manager.

    vllm_mlx doesn't use the async engine client pattern - the engine
    is loaded synchronously via load_model(). This yields None to satisfy
    the context manager protocol.
    """
    yield None
