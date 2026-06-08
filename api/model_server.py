from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict

from config.settings import get_settings


class ModelHealthResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: str
    model_name: str


settings = get_settings()
app = FastAPI(title=f"{settings.app_name} model server")


@app.get("/health", response_model=ModelHealthResponse)
async def health() -> ModelHealthResponse:
    return ModelHealthResponse(status="ok", model_name=settings.model_name)
