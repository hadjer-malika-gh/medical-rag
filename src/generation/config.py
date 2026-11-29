"""Configuration for local Ollama answer generation."""

OLLAMA_MODEL_NAME = "llama3.1:8b"
OLLAMA_HOST: str | None = None
GENERATION_TEMPERATURE = 0.1
GENERATION_STREAM = False
