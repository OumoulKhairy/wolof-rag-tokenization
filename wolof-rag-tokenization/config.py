"""Configuration centrale du projet (chemins, modèles, paramètres de chunking)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KB_DIR = ROOT / "knowledge_base"
CHROMA_DIR = ROOT / "chroma_db"
RESULTS_DIR = ROOT / "results"

# Modèles servis par Ollama (surcharger avec la variable d'environnement OLLAMA_MODELS).
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
MODELS: list[str] = [
    m.strip() for m in os.getenv("OLLAMA_MODELS", "qwen2.5,llama3.1,mistral,gemma2").split(",") if m.strip()
]
# Modèle utilisé pour le RAG et l'agent : à fixer APRÈS avoir lu results/tableau1_llms_seuls.csv.
BEST_MODEL = os.getenv("BEST_MODEL", "mistral")
# Modèle « juge » de RAGAS (local, aucune clé API requise).
JUDGE_MODEL = os.getenv("JUDGE_MODEL", BEST_MODEL)

# Modèle d'embeddings multilingue. Attention : il n'est pas entraîné sur le wolof,
# la récupération sur du texte wolof est donc moins fiable que sur du français.
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

SYSTEM_PROMPT = (
    "Tu es un expert en linguistique wolof. "
    "Réponds de manière précise et concise en français. "
    "Si tu n'es pas sûr, dis-le au lieu d'inventer."
)
