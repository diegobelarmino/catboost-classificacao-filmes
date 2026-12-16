"""Persistência do CatBoostClassifier treinado e do model card."""

from __future__ import annotations

import json
from pathlib import Path

from catboost import CatBoostClassifier

from .dados import ALVOS, CATEGORICAS, NOMES_ROTULOS, PREDITORAS
from .modelo import Resultado

PASTA_PADRAO = "models"


def salvar_modelo(
    modelo: CatBoostClassifier,
    resultado: Resultado,
    pasta: str | Path = PASTA_PADRAO,
) -> tuple[Path, Path]:
    """Grava o modelo nativo `.cbm` e os metadados em JSON."""
    destino = Path(pasta)
    destino.mkdir(parents=True, exist_ok=True)

    caminho_modelo = destino / "modelo.cbm"
    caminho_card = destino / "model_card.json"
    modelo.save_model(str(caminho_modelo))

    card = {
        "algoritmo": "CatBoostClassifier",
        "loss_function": "MultiLogloss",
        "parametros": {
            "depth": resultado.depth,
            "learning_rate": resultado.learning_rate,
            "iterations": resultado.iterations,
            "l2_leaf_reg": resultado.l2_leaf_reg,
            "boosting_type": resultado.boosting_type,
        },
        "preditores": PREDITORAS,
        "categoricas": CATEGORICAS,
        "alvos": ALVOS,
        "nomes_rotulos": NOMES_ROTULOS,
        "limiar": resultado.limiar,
        "metricas_teste": {
            "subset_accuracy": resultado.subset_accuracy,
            "hamming_loss": resultado.hamming_loss,
            "f1_micro": resultado.f1_micro,
            "f1_macro": resultado.f1_macro,
            "precisao_micro": resultado.precisao_micro,
            "revocacao_micro": resultado.revocacao_micro,
            "precisao_macro": resultado.precisao_macro,
            "revocacao_macro": resultado.revocacao_macro,
            "roc_auc_macro": resultado.roc_auc_macro,
            "pr_auc_macro": resultado.pr_auc_macro,
            "cardinalidade_real": resultado.cardinalidade_real,
            "cardinalidade_prevista": resultado.cardinalidade_prevista,
        },
        "aviso": (
            "Modelo treinado no dataset sintético de 2.000 filmes do desafio "
            "(10 features, 3 rótulos multirrótulo). Os rótulos têm regras de limiar "
            "quase determinísticas com ruído aleatório; o desempenho não deve ser "
            "generalizado para catálogo real. O limiar salvo é 0,5."
        ),
    }
    caminho_card.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho_modelo, caminho_card


def carregar_modelo(pasta: str | Path = PASTA_PADRAO) -> tuple[CatBoostClassifier, dict]:
    """Carrega modelo e model card, falhando cedo se algo estiver ausente."""
    origem = Path(pasta)
    caminho_modelo = origem / "modelo.cbm"
    caminho_card = origem / "model_card.json"
    if not caminho_modelo.exists() or not caminho_card.exists():
        raise FileNotFoundError(f"Modelo ou model card ausente em {origem}; rode 'filmes treinar'.")
    modelo = CatBoostClassifier()
    modelo.load_model(str(caminho_modelo))
    card = json.loads(caminho_card.read_text(encoding="utf-8"))
    return modelo, card
