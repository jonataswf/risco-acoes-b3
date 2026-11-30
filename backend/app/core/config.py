"""Configuracao do backend (lida de variaveis de ambiente, com defaults)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # .../risco-acoes-b3

MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "ml" / "artifacts"))
PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", ROOT / "data" / "processed"))
CORS_ORIGINS = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://localhost:4173,http://localhost:3000",
).split(",")
