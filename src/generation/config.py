"""Configuration for answer generation (Ollama by default, or OpenAI / Groq)."""

import os

# Override without editing code, e.g. in PowerShell:
#   $env:STETHOSCOPE_OLLAMA_MODEL = "llama3.2:3b"; venv\Scripts\python.exe app.py
OLLAMA_MODEL_NAME = os.environ.get("STETHOSCOPE_OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_HOST: str | None = None
GENERATION_TEMPERATURE = 0.1
GENERATION_STREAM = False

# Keep the model in memory between questions; Ollama's default (5 minutes)
# makes the first question after a pause pay the model load again.
OLLAMA_KEEP_ALIVE = "30m"

# Safety cap on answer length (tokens). On CPU every output token costs about
# 0.4 s with llama3.1:8b, so length is the main driver of response time. The
# prompt asks for ~120 words (~180 tokens); the cap only stops runaway output.
MAX_ANSWER_TOKENS = 400

# LLM provider for the model comparison. Ollama llama3.1:8b stays the default.
#   $env:STETHOSCOPE_LLM_PROVIDER = "groq"      # ollama | openai | groq
#   $env:STETHOSCOPE_LLM_MODEL = "llama-3.3-70b-versatile"
#   and set GROQ_API_KEY (or OPENAI_API_KEY for openai) in the environment.
# Keys are read only from these environment variables, never from files.
# All providers get the same prompt, temperature and output limit.
SUPPORTED_LLM_PROVIDERS = (
    "ollama",
    "openai",
    "groq",
    "openrouter",
)
LLM_PROVIDER = os.environ.get(
    "STETHOSCOPE_LLM_PROVIDER", "ollama"
).strip().lower()
# None means: the provider default below (STETHOSCOPE_OLLAMA_MODEL for Ollama).
LLM_MODEL_NAME = os.environ.get("STETHOSCOPE_LLM_MODEL") or None
DEFAULT_HOSTED_MODELS = {
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "nvidia/nemotron-3-ultra-550b-a55b:free",
}
# provider -> (base URL, API-key environment variable); both use the OpenAI client.
OPENAI_COMPATIBLE_PROVIDERS = {
    "openai": (None, "OPENAI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": (
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
    ),
}
# Seconds before a hosted request is abandoned and reported as an error.
HOSTED_LLM_TIMEOUT = 120.0
