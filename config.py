"""
config.py

Application configuration using environment variables.

Responsibilities:
- Load configuration from .env / environment
- Provide a single Settings object to the rest of the app
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    # OpenAI
    openai_api_key: str = Field(..., env="OPENAI_API_KEY")
    openai_model: str = Field("gpt-4o-mini", env="OPENAI_MODEL")

    # Neo4j
    neo4j_uri: str = Field("bolt://127.0.0.1:7687", env="NEO4J_URI")
    neo4j_user: str = Field("neo4j", env="NEO4J_USER")
    neo4j_password: str = Field(..., env="NEO4J_PASSWORD")

    # Vector DB path
    vector_db_dir: Path = Field(Path("./chroma_storage"), env="VECTOR_DB_DIR")

    # Embedding model
    embedding_model_name: str = Field(
        "all-MiniLM-L6-v2",
        env="EMBEDDING_MODEL_NAME",
    )

    # Logging level
    log_level: str = Field("INFO", env="LOG_LEVEL")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )


SETTINGS = Settings()