"""Ponto de entrada da API (FastAPI)."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import CORS_ORIGINS
from app.services.model_service import ModelService
from app.api.routes import router

app = FastAPI(
    title="API - Classificacao de Risco de Acoes da B3",
    description="Classifica acoes da B3 em Baixo, Medio ou Alto risco a partir "
                "de indicadores fundamentalistas (modelo de Machine Learning).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.service = ModelService()      # carrega o modelo uma vez, na inicializacao
app.include_router(router)


@app.get("/", tags=["sistema"])
def raiz():
    return {"mensagem": "API de Classificacao de Risco de Acoes da B3",
            "docs": "/docs"}
