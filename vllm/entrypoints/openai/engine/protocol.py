from pydantic import BaseModel
class ErrorResponse(BaseModel):
    def model_dump(self, *args, **kwargs): return {}
