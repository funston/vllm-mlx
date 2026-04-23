from pydantic import BaseModel
class LoadLoRAAdapterRequest(BaseModel):
    lora_name: str
    lora_path: str
