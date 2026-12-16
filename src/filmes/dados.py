"""Leitura e validação do dataset de filmes do desafio CatBoost.

O CSV tem 2.000 registros, 10 variáveis preditoras e 3 alvos binários
(`is_action`, `is_comedy`, `is_romance`) que podem coexistir no mesmo filme.
O arquivo original não é alterado: a leitura padroniza tipos, valida domínios
e expõe resumos de qualidade e dos rótulos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ARQUIVO_PADRAO = "data/raw/movies.csv"

ALVOS = ["is_action", "is_comedy", "is_romance"]
NOMES_ROTULOS = {"is_action": "Ação", "is_comedy": "Comédia", "is_romance": "Romance"}
NOMES_CURTOS = {"is_action": "action", "is_comedy": "comedy", "is_romance": "romance"}

NUMERICAS = [
    "duration_minutes",
    "cast_count",
    "has_superstars",
    "explosions_count",
    "dialogue_density",
    "has_romantic_scene",
    "humor_level",
    "violence_level",
]

BINARIAS = ["has_superstars", "has_romantic_scene"]
CATEGORICAS = ["music_style", "director_fame"]
INTEIRAS = [
    "duration_minutes",
    "cast_count",
    "has_superstars",
    "explosions_count",
    "has_romantic_scene",
]

# Ordem original do CSV, com as features antes dos alvos.
PREDITORAS = [
    "duration_minutes",
    "cast_count",
    "has_superstars",
    "explosions_count",
    "music_style",
    "director_fame",
    "dialogue_density",
    "has_romantic_scene",
    "humor_level",
    "violence_level",
]

COLUNAS = PREDITORAS + ALVOS

CATEGORIAS_VALIDAS: dict[str, set[str]] = {
    "music_style": {"acoustic", "electronic", "jazz", "orchestral", "pop"},
    "director_fame": {"low", "medium", "high"},
}


class ErroDeDados(ValueError):
    """A base não tem o formato esperado."""


def _verificar_colunas(base: pd.DataFrame, colunas: list[str]) -> None:
    faltando = [coluna for coluna in colunas if coluna not in base.columns]
    if faltando:
        raise ErroDeDados(f"Colunas ausentes: {', '.join(faltando)}")


def _inteirizar(base: pd.DataFrame, coluna: str) -> None:
    serie = base[coluna]
    if serie.isna().any():
        return
    if (serie % 1 != 0).any():
        raise ErroDeDados(f"'{coluna}' precisa conter valores inteiros.")
    base[coluna] = serie.astype("int64")


def _validar_faixas(base: pd.DataFrame) -> None:
    if (base["duration_minutes"] <= 0).any():
        raise ErroDeDados("'duration_minutes' precisa ser positiva.")
    if (base["cast_count"] <= 0).any():
        raise ErroDeDados("'cast_count' precisa ser positivo.")
    if (base["explosions_count"] < 0).any():
        raise ErroDeDados("'explosions_count' não pode ser negativo.")
    if (base["dialogue_density"] < 0).any():
        raise ErroDeDados("'dialogue_density' não pode ser negativa.")
    for coluna in BINARIAS:
        if not set(base[coluna].unique()) <= {0, 1}:
            raise ErroDeDados(f"'{coluna}' só pode ter 0 ou 1.")
    for coluna in ("humor_level", "violence_level"):
        if not base[coluna].between(0, 10).all():
            raise ErroDeDados(f"'{coluna}' precisa estar entre 0 e 10.")
    for coluna, categorias in CATEGORIAS_VALIDAS.items():
        invalidas = set(base[coluna].astype(str)) - categorias
        if invalidas:
            exemplos = ", ".join(sorted(invalidas))
            raise ErroDeDados(f"'{coluna}' tem categorias desconhecidas: {exemplos}.")


def validar(base: pd.DataFrame, *, exigir_alvos: bool = True) -> None:
    """Falha cedo em nulo, alvo inválido, faixa impossível ou categoria desconhecida."""
    colunas = PREDITORAS + (ALVOS if exigir_alvos else [])
    _verificar_colunas(base, colunas)
    if base.empty:
        raise ErroDeDados("A base está vazia.")
    if base[colunas].isna().any().any():
        nulos = base[colunas].isna().sum()
        detalhes = ", ".join(f"{coluna}={int(qtd)}" for coluna, qtd in nulos.items() if qtd)
        raise ErroDeDados(f"A base tem valores nulos ({detalhes}).")
    if exigir_alvos:
        for alvo in ALVOS:
            if not set(base[alvo].unique()) <= {0, 1}:
                raise ErroDeDados(f"'{alvo}' só pode ter 0 ou 1.")
        if len(base) < 100:
            raise ErroDeDados("Base pequena demais para treinar e avaliar.")
    _validar_faixas(base)


def carregar(caminho: str | Path = ARQUIVO_PADRAO) -> pd.DataFrame:
    """Lê, padroniza e valida o CSV de filmes."""
    origem = Path(caminho)
    if not origem.exists():
        raise ErroDeDados(f"Arquivo não encontrado: {origem}")

    base = pd.read_csv(origem)
    _verificar_colunas(base, COLUNAS)
    base = base[COLUNAS].copy()

    for coluna in NUMERICAS:
        base[coluna] = pd.to_numeric(base[coluna], errors="coerce")
    for coluna in INTEIRAS:
        _inteirizar(base, coluna)
    for coluna in CATEGORICAS:
        base[coluna] = base[coluna].astype("string").str.strip()
        base[coluna] = base[coluna].astype(object)

    validar(base)
    return base.reset_index(drop=True)


def combinacao_rotulos(base: pd.DataFrame) -> pd.Series:
    """Combinação de gêneros por filme, na ordem de ALVOS ("nenhum" se vazia)."""
    arr = base[ALVOS].to_numpy(dtype=int)
    nomes = np.asarray([NOMES_CURTOS[alvo] for alvo in ALVOS], dtype=object)
    textos = ["+".join(nomes[linha.astype(bool)]) if linha.any() else "nenhum" for linha in arr]
    return pd.Series(textos, index=base.index, name="combinacao")


def resumo(base: pd.DataFrame) -> dict[str, int | float]:
    """Números básicos da base para terminal e relatório."""
    arr = base[ALVOS].to_numpy(dtype=int)
    quantidades = arr.sum(axis=1)
    return {
        "registros": int(len(base)),
        "colunas": int(len(COLUNAS)),
        "preditores": int(len(PREDITORAS)),
        "alvos": int(len(ALVOS)),
        "nulos": int(base[COLUNAS].isna().sum().sum()),
        "duplicados": int(base[COLUNAS].duplicated().sum()),
        "filmes_sem_rotulo": int((quantidades == 0).sum()),
        "filmes_multirrotulo": int((quantidades >= 2).sum()),
        "rotulos_por_filme": float(quantidades.mean()),
        "taxa_action": float(base["is_action"].mean()),
        "taxa_comedy": float(base["is_comedy"].mean()),
        "taxa_romance": float(base["is_romance"].mean()),
    }


def resumo_faixas(base: pd.DataFrame) -> dict[str, float]:
    """Mínimo e máximo das numéricas e contagens de categorias."""
    saida: dict[str, float] = {}
    for coluna in NUMERICAS:
        saida[f"{coluna}_min"] = float(base[coluna].min())
        saida[f"{coluna}_max"] = float(base[coluna].max())
    for coluna in CATEGORICAS:
        saida[f"{coluna}_categorias"] = int(base[coluna].nunique())
    return saida


def matriz_alvos(base: pd.DataFrame) -> np.ndarray:
    """Matriz 0/1 (n × 3) dos alvos, na ordem de ALVOS."""
    return base[ALVOS].to_numpy(dtype=int)
