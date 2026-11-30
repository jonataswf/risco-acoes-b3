"""Carrega a configuracao (thresholds.yaml) e expoe caminhos do projeto."""
from pathlib import Path
import yaml

ML_DIR = Path(__file__).resolve().parents[1]      # .../risco-acoes-b3/ml
PROJECT_DIR = ML_DIR.parent                        # .../risco-acoes-b3


def load_config(path: str | None = None) -> dict:
    path = Path(path) if path else ML_DIR / "config" / "thresholds.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
