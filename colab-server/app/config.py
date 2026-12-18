from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    model_id: str
    max_input_tokens: int
    generation_seconds: int
    access_token: str
    request_limit: int
    request_window_seconds: int
    model_path: str = ""


def get_settings() -> Settings:
    model_id = os.getenv("LLM_MODEL_ID", "Qwen/Qwen3.5-4B").strip()
    if model_id not in {"Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"}:
        raise ValueError("LLM_MODEL_ID must be Qwen/Qwen3.5-4B or Qwen/Qwen3.5-9B")
    model_path = os.getenv("LLM_MODEL_PATH", "").strip()
    if model_path and not Path(model_path).is_absolute():
        raise ValueError("LLM_MODEL_PATH must be an absolute local directory")
    return Settings(
        model_id=model_id,
        max_input_tokens=3072,
        generation_seconds=60,
        access_token=os.getenv("UPSIST_ACCESS_TOKEN", "").strip(),
        request_limit=max(1, int(os.getenv("REQUEST_LIMIT", "15"))),
        request_window_seconds=max(10, int(os.getenv("REQUEST_WINDOW_SECONDS", "60"))),
        model_path=model_path,
    )
