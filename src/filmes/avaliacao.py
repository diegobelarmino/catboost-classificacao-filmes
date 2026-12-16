"""Métricas de classificação multirrótulo (3 gêneros que podem coexistir).

Além de métricas por rótulo (precisão, revocação, F1, ROC-AUC, PR-AUC), o
relatório usa subset accuracy (filme exatamente certo), hamming loss (fração
de decisões erradas) e F1 micro/macro. O limiar padrão é 0,5; a tabela de
limiares mostra o trade-off e é diagnóstico, não critério de escolha do modelo.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _converter(
    y_real: Sequence[Sequence[int]], probabilidade: Sequence[Sequence[float]]
) -> tuple[np.ndarray, np.ndarray]:
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    if real.ndim != 2 or prob.ndim != 2 or real.shape != prob.shape:
        raise ValueError("Real e probabilidade precisam ser matrizes n × rótulos de mesmo tamanho.")
    if real.shape[0] == 0 or real.shape[1] == 0:
        raise ValueError("A avaliação precisa de pelo menos um exemplo e um rótulo.")
    if not np.isin(real, [0, 1]).all():
        raise ValueError("Os rótulos reais só podem conter 0 e 1.")
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("As probabilidades precisam estar entre 0 e 1.")
    return real, prob


def _validar_limiar(limiar: float) -> None:
    if not 0 <= limiar <= 1:
        raise ValueError("O limiar precisa estar entre 0 e 1.")


def metricas_rotulo(
    y_real: Sequence[int],
    probabilidade: Sequence[float],
    limiar: float = 0.5,
) -> dict[str, float]:
    """Métricas binárias de um único gênero."""
    _validar_limiar(limiar)
    real = np.asarray(y_real, dtype=int)
    prob = np.asarray(probabilidade, dtype=float)
    if real.ndim != 1 or prob.ndim != 1 or real.shape != prob.shape or len(real) == 0:
        raise ValueError("Real e probabilidade precisam ter o mesmo tamanho e serem vetores.")
    if not np.isin(real, [0, 1]).all():
        raise ValueError("Os rótulos reais só podem conter 0 e 1.")
    if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("As probabilidades precisam estar entre 0 e 1.")

    previsto = (prob >= limiar).astype(int)
    tn = int(((real == 0) & (previsto == 0)).sum())
    fp = int(((real == 0) & (previsto == 1)).sum())
    fn = int(((real == 1) & (previsto == 0)).sum())
    tp = int(((real == 1) & (previsto == 1)).sum())

    revocacao = tp / (tp + fn) if tp + fn else 0.0
    especificidade = tn / (tn + fp) if tn + fp else 0.0
    precisao = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precisao * revocacao / (precisao + revocacao) if precisao + revocacao else 0.0
    acuracia = (tp + tn) / len(real)
    if len(np.unique(real)) == 2:
        roc_auc = float(roc_auc_score(real, prob))
        pr_auc = float(average_precision_score(real, prob))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")
    return {
        "suporte": int(real.sum()),
        "previstos": int(previsto.sum()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precisao": float(precisao),
        "revocacao": float(revocacao),
        "f1": float(f1),
        "especificidade": float(especificidade),
        "acuracia": float(acuracia),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def _media_ignorando_nan(valores: Sequence[float]) -> float:
    arr = np.asarray(valores, dtype=float)
    validos = arr[~np.isnan(arr)]
    return float(validos.mean()) if len(validos) else float("nan")


def metricas_multilabel(
    y_real: Sequence[Sequence[int]],
    probabilidade: Sequence[Sequence[float]],
    limiar: float = 0.5,
) -> dict[str, float]:
    """Métricas agregadas: subset accuracy, hamming loss, F1 micro/macro e AUCs."""
    _validar_limiar(limiar)
    real, prob = _converter(y_real, probabilidade)
    previsto = (prob >= limiar).astype(int)

    por_rotulo = [
        metricas_rotulo(real[:, indice], prob[:, indice], limiar) for indice in range(real.shape[1])
    ]
    tp = sum(item["tp"] for item in por_rotulo)
    fp = sum(item["fp"] for item in por_rotulo)
    fn = sum(item["fn"] for item in por_rotulo)
    micro_precisao = tp / (tp + fp) if tp + fp else 0.0
    micro_revocacao = tp / (tp + fn) if tp + fn else 0.0
    micro_f1 = (
        2 * micro_precisao * micro_revocacao / (micro_precisao + micro_revocacao)
        if micro_precisao + micro_revocacao
        else 0.0
    )
    cardinalidade_real = real.sum(axis=1)
    cardinalidade_prevista = previsto.sum(axis=1)
    return {
        "limiar": float(limiar),
        "subset_accuracy": float(np.all(previsto == real, axis=1).mean()),
        "hamming_loss": float((previsto != real).mean()),
        "f1_micro": float(micro_f1),
        "f1_macro": _media_ignorando_nan([item["f1"] for item in por_rotulo]),
        "precisao_micro": float(micro_precisao),
        "revocacao_micro": float(micro_revocacao),
        "precisao_macro": _media_ignorando_nan([item["precisao"] for item in por_rotulo]),
        "revocacao_macro": _media_ignorando_nan([item["revocacao"] for item in por_rotulo]),
        "roc_auc_macro": _media_ignorando_nan([item["roc_auc"] for item in por_rotulo]),
        "pr_auc_macro": _media_ignorando_nan([item["pr_auc"] for item in por_rotulo]),
        "cardinalidade_real": float(cardinalidade_real.mean()),
        "cardinalidade_prevista": float(cardinalidade_prevista.mean()),
        "taxa_sem_rotulo_real": float((cardinalidade_real == 0).mean()),
        "taxa_sem_rotulo_prevista": float((cardinalidade_prevista == 0).mean()),
    }


def metricas_por_rotulo(
    y_real: Sequence[Sequence[int]],
    probabilidade: Sequence[Sequence[float]],
    limiar: float = 0.5,
    alvos: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Tabela com uma linha por gênero."""
    _validar_limiar(limiar)
    real, prob = _converter(y_real, probabilidade)
    nomes = list(alvos) if alvos is not None else [f"rotulo_{i}" for i in range(real.shape[1])]
    if len(nomes) != real.shape[1]:
        raise ValueError("A lista de alvos precisa ter uma entrada por coluna.")
    linhas = []
    for indice, nome in enumerate(nomes):
        item = metricas_rotulo(real[:, indice], prob[:, indice], limiar)
        linhas.append({"alvo": nome, **item})
    return pd.DataFrame(linhas)


def matrizes_confusao(
    y_real: Sequence[Sequence[int]],
    probabilidade: Sequence[Sequence[float]],
    limiar: float = 0.5,
) -> np.ndarray:
    """Matrizes [[tn, fp], [fn, tp]] para cada rótulo, shape (n_rotulos, 2, 2)."""
    _validar_limiar(limiar)
    real, prob = _converter(y_real, probabilidade)
    previsto = (prob >= limiar).astype(int)
    matrizes = []
    for indice in range(real.shape[1]):
        r = real[:, indice]
        p = previsto[:, indice]
        matrizes.append(
            [
                [int(((r == 0) & (p == 0)).sum()), int(((r == 0) & (p == 1)).sum())],
                [int(((r == 1) & (p == 0)).sum()), int(((r == 1) & (p == 1)).sum())],
            ]
        )
    return np.asarray(matrizes, dtype=int)


def prever_rotulos(probabilidade: Sequence[Sequence[float]], limiar: float = 0.5) -> np.ndarray:
    """Converte probabilidades em matriz 0/1 dado um limiar global."""
    _validar_limiar(limiar)
    prob = np.asarray(probabilidade, dtype=float)
    if prob.ndim != 2:
        raise ValueError("As probabilidades precisam ser uma matriz n × rótulos.")
    return (prob >= limiar).astype(int)


def baseline_zeros(y_real: Sequence[Sequence[int]]) -> dict[str, float]:
    """Política de prever 0 nos três gêneros (baseline ingênuo)."""
    real = np.asarray(y_real, dtype=int)
    return metricas_multilabel(real, np.zeros_like(real, dtype=float), 0.5)


def tabela_limiares(
    y_real: Sequence[Sequence[int]],
    probabilidade: Sequence[Sequence[float]],
    limiares: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Métricas agregadas e F1 por rótulo ao longo de limiares globais."""
    real, prob = _converter(y_real, probabilidade)
    if limiares is None:
        limiares = [round(float(valor), 2) for valor in np.arange(0.05, 0.96, 0.05)]
    linhas = []
    for limiar in limiares:
        _validar_limiar(limiar)
        agregado = metricas_multilabel(real, prob, limiar)
        linha = {
            "limiar": float(limiar),
            "subset_accuracy": agregado["subset_accuracy"],
            "hamming_loss": agregado["hamming_loss"],
            "micro_f1": agregado["f1_micro"],
            "macro_f1": agregado["f1_macro"],
            "macro_precisao": agregado["precisao_macro"],
            "macro_revocacao": agregado["revocacao_macro"],
        }
        for indice in range(real.shape[1]):
            item = metricas_rotulo(real[:, indice], prob[:, indice], limiar)
            linha[f"f1_rotulo_{indice}"] = item["f1"]
        linhas.append(linha)
    return pd.DataFrame(linhas)


def melhor_limiar_por_macro_f1(
    y_real: Sequence[Sequence[int]],
    probabilidade: Sequence[Sequence[float]],
) -> dict[str, float]:
    """Limiar global que maximiza F1 macro no teste — diagnóstico descritivo."""
    grade = np.round(np.arange(0.05, 0.951, 0.01), 2)
    tabela = tabela_limiares(y_real, probabilidade, limiares=grade)
    melhor = tabela.loc[tabela["macro_f1"].idxmax()]
    return {
        "limiar": float(melhor["limiar"]),
        "macro_f1": float(melhor["macro_f1"]),
        "micro_f1": float(melhor["micro_f1"]),
        "subset_accuracy": float(melhor["subset_accuracy"]),
        "hamming_loss": float(melhor["hamming_loss"]),
        "macro_precisao": float(melhor["macro_precisao"]),
        "macro_revocacao": float(melhor["macro_revocacao"]),
    }
