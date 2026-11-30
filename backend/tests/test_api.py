"""Teste de fumaca da API usando o TestClient do FastAPI."""
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_listar_acoes():
    r = client.get("/acoes?limit=5")
    assert r.status_code == 200 and len(r.json()) == 5


def test_classificar_empresa_arriscada():
    body = {"div_liq_ebit": 6, "liq_corrente": 0.7, "roe": 2,
            "roic": 3, "margem_liquida": -4, "margem_ebit": -5}
    r = client.post("/classificar", json=body)
    assert r.status_code == 200 and r.json()["classe_risco"] == "Alto"
