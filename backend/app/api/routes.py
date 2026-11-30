"""Rotas da API REST de classificacao de risco."""
from fastapi import APIRouter, HTTPException, Query, Request
from app.schemas.schemas import IndicadoresIn, ClassificacaoOut

router = APIRouter()


def _svc(request: Request):
    return request.app.state.service


@router.get("/health", tags=["sistema"])
def health(request: Request):
    return _svc(request).health()


@router.get("/modelo", tags=["modelo"])
def resumo_modelo(request: Request):
    """Metricas, importancia dos indicadores e matriz de confusao (para o dashboard)."""
    return _svc(request).resumo_modelo()


@router.get("/acoes", tags=["acoes"])
def listar_acoes(request: Request,
                 classe: str | None = Query(None, description="Filtra por classe: Baixo, Medio, Alto"),
                 limit: int | None = Query(None, ge=1, le=1000)):
    return _svc(request).listar_acoes(classe=classe, limit=limit)


@router.get("/acoes/{ticker}", tags=["acoes"])
def obter_acao(request: Request, ticker: str):
    acao = _svc(request).obter_acao(ticker)
    if not acao:
        raise HTTPException(status_code=404, detail=f"Acao '{ticker}' nao encontrada")
    return acao


@router.post("/classificar", response_model=ClassificacaoOut, tags=["modelo"])
def classificar(request: Request, indicadores: IndicadoresIn):
    """Classifica o risco a partir dos indicadores informados."""
    return _svc(request).classificar(indicadores.model_dump())
