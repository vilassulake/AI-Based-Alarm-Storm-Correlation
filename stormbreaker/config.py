from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STORMBREAKER_", env_file=".env", extra="ignore")

    # LLM used by the agents: none | anthropic | bedrock | openai | ollama
    llm_provider: str = "none"
    llm_model: str | None = None
    aws_region: str = "eu-north-1"
    ollama_url: str = "http://localhost:11434"
    max_agent_steps: int = 14

    # Graph database; leave neo4j_uri empty to use the in-memory graph
    neo4j_uri: str | None = None
    neo4j_user: str = "neo4j"
    neo4j_password: str = "stormbreaker123"

    topology_seed: int = 42


@lru_cache
def get_settings() -> Settings:
    return Settings()
