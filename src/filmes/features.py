"""Entrada do modelo: matriz de features/alvos e linha para predição interativa.

CatBoost lida nativamente com variáveis categóricas (`cat_features`), então as
dez features entram sem one-hot e sem padronização. Nenhuma coluna é descartada.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from .dados import ALVOS, CATEGORICAS, NUMERICAS, PREDITORAS, validar

INTEIRAS = [
    "duration_minutes",
    "cast_count",
    "has_superstars",
    "explosions_count",
    "has_romantic_scene",
]


def matriz(base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """X com as 10 preditoras na ordem original e y com os 3 alvos binários."""
    return base[PREDITORAS].copy(), base[ALVOS].copy()


def montar_linha(dados: Mapping[str, object]) -> pd.DataFrame:
    """Monta e valida uma linha de entrada para predição interativa."""
    faltando = [coluna for coluna in PREDITORAS if coluna not in dados]
    if faltando:
        raise ValueError(f"Variáveis ausentes: {', '.join(faltando)}")

    linha = pd.DataFrame([{coluna: dados[coluna] for coluna in PREDITORAS}])
    for coluna in NUMERICAS:
        linha[coluna] = pd.to_numeric(linha[coluna], errors="coerce")
    for coluna in INTEIRAS:
        if linha[coluna].notna().all():
            if (linha[coluna] % 1 != 0).any():
                raise ValueError(f"'{coluna}' precisa conter valores inteiros.")
            linha[coluna] = linha[coluna].astype("int64")
    for coluna in CATEGORICAS:
        if linha[coluna].notna().all():
            linha[coluna] = linha[coluna].astype(str).str.strip()
    validar(linha, exigir_alvos=False)
    return linha[PREDITORAS]
