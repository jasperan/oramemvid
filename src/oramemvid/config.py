from functools import lru_cache
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    oracle_dsn: str = "localhost:1523/FREEPDB1"
    oracle_user: str = "oramemvid"
    oracle_password: str = ""
    oracle_admin_user: str | None = None
    oracle_admin_password: str | None = None
    llm_provider: Literal["ollama", "muse"] = "ollama"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:9b"
    muse_base_url: str = "http://127.0.0.1:8020/v1"
    muse_model: str = "muse-glimmer"
    muse_max_tokens: int = 4096
    embedding_provider: Literal["oracle_onnx", "ollama", "sentence_transformers"] = "oracle_onnx"
    onnx_model_name: str = "all_minilm_l6_v2"
    onnx_directory_name: str = "onnx_model_dir"
    ollama_embed_model: str = "all-minilm"
    chunk_size: int = 512
    chunk_overlap: int = 50
    max_upload_bytes: int = 50 * 1024 * 1024
    allowed_upload_extensions: str = ".txt,.pdf,.docx,.xlsx,.pptx"
    require_oracle_text: bool = False
    require_vector_index: bool = False
    compress_payloads: bool = True

    model_config = {"env_prefix": "ORAMEMVID_", "env_file": ".env"}

    @field_validator("chunk_size", "max_upload_bytes", "muse_max_tokens")
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("must be greater than 0")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def _non_negative_int(cls, value: int) -> int:
        if value < 0:
            raise ValueError("must be greater than or equal to 0")
        return value

    @model_validator(mode="after")
    def _validate_chunk_window(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def upload_extension_set(self) -> set[str]:
        return {
            ext.strip().lower()
            for ext in self.allowed_upload_extensions.split(",")
            if ext.strip()
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
