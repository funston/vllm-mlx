from vllm_mlx.server import app as mlx_app, load_model
from fastapi import FastAPI
import asyncio

def build_app(args, supported_tasks=None, model_config=None):
    if not hasattr(mlx_app.state, 'engine_client'):
        class DummyEngineClient:
            async def get_current_kv_cache_size(self): return 1024 * 1024 * 1024
            async def check_health(self): pass
            model_config = type('Config', (), {'get_vocab_size': lambda: 32000, 'get_hidden_size': lambda: 4096, 'get_head_size': lambda: 128, 'get_total_num_kv_heads': lambda: 32, 'hf_text_config': type('Config', (), {'num_hidden_layers': 32, 'num_attention_heads': 32, 'intermediate_size': 11008})()})()
        mlx_app.state.engine_client = DummyEngineClient()

    # Load model using vllm-mlx's load_model function
    load_model(args.model)

    return mlx_app

async def init_app_state(engine_client, app_state, args, supported_tasks=None):
    app_state.engine_client = engine_client

def decorate_logs(name):
    pass

def setup_server(args): 
    # Force engine to 8001
    class DummySocket:
        def close(self): pass
        def fileno(self): return -1
    
    return f"{args.host}:8001", DummySocket()

def get_uvicorn_log_config(args):
    return None

def build_async_engine_client(args, client_config=None):
    class Dummy:
        def __init__(self):
            self.model_config = type('Config', (), {
                'get_vocab_size': lambda: 32000, 
                'get_hidden_size': lambda: 4096, 
                'get_head_size': lambda: 128, 
                'get_total_num_kv_heads': lambda: 32, 
                'hf_text_config': type('Config', (), {
                    'num_hidden_layers': 32, 
                    'num_attention_heads': 32, 
                    'intermediate_size': 11008
                })()
            })()
        async def __aenter__(self): 
            return self
        async def __aexit__(self, *args): pass
        async def get_supported_tasks(self): return []
        async def check_health(self): pass
        async def get_current_kv_cache_size(self): return 1024 * 1024 * 1024
    return Dummy()
