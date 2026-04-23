import asyncio
import uvicorn
import logging

logger = logging.getLogger(__name__)

async def serve_http(
    app,
    sock=None,
    host="0.0.0.0",
    port=8001,
    log_level="info",
    access_log=True,
    timeout_keep_alive=5,
    enable_ssl_refresh=False,
    ssl_keyfile=None,
    ssl_certfile=None,
    ssl_ca_certs=None,
    ssl_cert_reqs=0,
    h11_max_incomplete_event_size=16384,
    h11_max_header_count=100,
    **kwargs
):
    """
    Start uvicorn server with the FastAPI app.
    Compatible with standard vLLM's serve_http interface.
    """
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level=log_level,
        access_log=access_log,
        timeout_keep_alive=timeout_keep_alive,
    )

    server = uvicorn.Server(config)

    logger.info(f"Starting uvicorn server on {host}:{port}")

    # Run server - this will block until shutdown
    await server.serve()

    # Return a task for compatibility
    return asyncio.create_task(asyncio.sleep(0))
