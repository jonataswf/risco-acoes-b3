"""Schemas de entrada e saida (validacao com Pydantic)."""
from typing import Optional
from pydantic import BaseModel, Field


class IndicadoresIn(BaseModel):
    """Indicadores de uma acao. Campos ausentes sao imputados pela mediana."""
    div_liq_ebit: Optional[float] = Field(None, description="Divida Liquida / EBIT")
    liq_corrente: Optional[float] = Field(None, description="Liquidez Corrente")
    roe: Optional[float] = Field(None, description="ROE (%)")
    roic: Optional[float] = Field(None, description="ROIC (%)")
    margem_liquida: Optional[float] = Field(None, description="Margem Liquida (%)")
    margem_ebit: Optional[float] = Field(None, description="Margem EBIT (%)")
    pl: Optional[float] = Field(None, description="P/L")
    pvp: Optional[float] = Field(None, description="P/VP")
    dy: Optional[float] = Field(None, description="Dividend Yield (%)")
    roa: Optional[float] = Field(None, description="ROA (%)")
    liq_media_diaria: Optional[float] = Field(None, description="Liquidez Media Diaria")


class ClassificacaoOut(BaseModel):
    classe_risco: str
    confianca: float
    probabilidades: dict
    indicadores_usados: dict
