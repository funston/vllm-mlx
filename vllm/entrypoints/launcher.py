"""
vLLM launcher compatibility for vllm_mlx.

Provides HTTP serving utilities that match vLLM's API.
"""

import uvicorn

async def serve_http(
    app,
    sock=None,
    enable_ssl_refresh=False,
    host="0.0.0.0",
    port=8000,
    log_level="info",
    access_log=True,
    timeout_keep_alive=5,
    ssl_keyfile=None,
    ssl_certfile=None,
    ssl_ca_certs=None,
    ssl_cert_reqs=0,
    h11_max_incomplete_event_size=None,
    h11_max_header_count=None,
    **kwargs
):
    """
    Serve FastAPI app via uvicorn.

    This matches vLLM's serve_http() signature.
    """
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level=log_level,
        access_log=access_log,
        timeout_keep_alive=timeout_keep_alive,
        **kwargs
    )

    server = uvicorn.Server(config)

    # Run server and return the coroutine
    return await server.serve()
