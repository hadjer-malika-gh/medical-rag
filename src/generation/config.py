"""Configuration for local Ollama answer generation."""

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
