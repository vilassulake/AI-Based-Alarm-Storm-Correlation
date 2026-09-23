"""Chat-model factory. Any LangChain chat model with tool calling works."""
from __future__ import annotations

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-4-5-20251001",
    "bedrock": "eu.amazon.nova-pro-v1:0",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.1",
}


def make_llm(provider: str | None, model: str | None = None, *, aws_region: str = "eu-north-1",
             ollama_url: str = "http://localhost:11434"):
    provider = (provider or "none").lower()
    if provider == "none":
        return None
    model = model or DEFAULT_MODELS.get(provider)
    if provider == "anthropic":      # needs ANTHROPIC_API_KEY
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=0, max_tokens=2048)
    if provider == "bedrock":        # uses your AWS credentials
        from langchain_aws import ChatBedrockConverse
        return ChatBedrockConverse(model=model, region_name=aws_region, temperature=0, max_tokens=2048)
    if provider == "openai":         # pip install langchain-openai; needs OPENAI_API_KEY
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0)
    if provider == "ollama":         # free, local: pip install langchain-ollama; ollama pull llama3.1
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model, base_url=ollama_url, temperature=0)
    raise ValueError(f"unknown LLM provider '{provider}'")
