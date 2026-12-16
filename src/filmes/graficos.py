"""Figuras do relatório (backend Agg, sem depender de display)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .avaliacao import matrizes_confusao
from .dados import ALVOS, NOMES_ROTULOS
from .perfil import (
    balanceamento,
    cardinalidade,
    combinacoes,
    correlacoes,
    regras_de_fronteira,
)

AZUL = "#1f4e79"
VERMELHO = "#b3392e"
ROXO = "#6d4c9f"
VERDE = "#2e7d4f"
LARANJA = "#c46a1a"
CINZA = "#4d4d4d"
CINZA_CLARO = "#9e9e9e"
FUNDO = "#fbfbfb"

CORES_ROTULO = {
    "is_action": VERMELHO,
    "is_comedy": AZUL,
    "is_romance": ROXO,
}

NOMES_FEATURES = {
    "duration_minutes": "Duração (min)",
    "cast_count": "Elenco",
    "has_superstars": "Superestrelas",
    "explosions_count": "Explosões",
    "music_style": "Trilha sonora",
    "director_fame": "Fama do diretor",
    "dialogue_density": "Densidade de diálogo",
    "has_romantic_scene": "Cena romântica",
    "humor_level": "Nível de humor",
    "violence_level": "Nível de violência",
}


def _milhar(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _pct(valor: float) -> str:
    return f"{valor * 100:.1f}%".replace(".", ",")


def _estilo() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": FUNDO,
            "axes.facecolor": FUNDO,
            "axes.edgecolor": "#cccccc",
            "axes.labelcolor": CINZA,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "xtick.color": CINZA,
            "ytick.color": CINZA,
            "text.color": CINZA,
            "grid.color": "#e6e6e6",
            "font.family": "DejaVu Sans",
            "figure.autolayout": True,
        }
    )


def _salvar(fig: plt.Figure, destino: Path) -> Path:
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return destino


def balanceamento_e_cardinalidade(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    tabela = balanceamento(base)
    card = cardinalidade(base)
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.4))

    cores = [CORES_ROTULO[rotulo] for rotulo in tabela["rotulo"]]
    barras = eixos[0].bar(tabela["nome"], tabela["suporte"], color=cores, width=0.55)
    eixos[0].bar_label(
        barras,
        labels=[
            f"{_milhar(qtd)}\n({_pct(prop)})"
            for qtd, prop in zip(tabela["suporte"], tabela["proporcao"], strict=True)
        ],
        padding=4,
        fontsize=9,
    )
    eixos[0].set_title("Filmes positivos por gênero")
    eixos[0].set_ylabel("Filmes")
    eixos[0].set_ylim(0, tabela["suporte"].max() * 1.25)
    eixos[0].grid(axis="y", linestyle=":", alpha=0.6)

    barras2 = eixos[1].bar(
        card["rotulos_por_filme"].astype(str),
        card["registros"],
        color=[CINZA, AZUL, VERDE, LARANJA],
        width=0.6,
    )
    eixos[1].bar_label(
        barras2,
        labels=[
            f"{_milhar(qtd)}\n({_pct(prop)})"
            for qtd, prop in zip(card["registros"], card["proporcao"], strict=True)
        ],
        padding=4,
        fontsize=9,
    )
    eixos[1].set_title("Quantidade de gêneros por filme (multirrótulo)")
    eixos[1].set_xlabel("Gêneros atribuídos ao mesmo filme")
    eixos[1].set_ylabel("Filmes")
    eixos[1].set_ylim(0, card["registros"].max() * 1.25)
    eixos[1].grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def combos_de_rotulos(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    tabela = combinacoes(base).sort_values("registros")
    rotulos = []
    for combinacao in tabela["combinacao"]:
        if combinacao == "nenhum":
            rotulos.append("Sem gênero")
        else:
            rotulos.append(
                "+".join(NOMES_ROTULOS[f"is_{parte}"] for parte in combinacao.split("+"))
            )
    fig, eixo = plt.subplots(figsize=(8.8, 4.8))
    barras = eixo.barh(rotulos, tabela["registros"], color=AZUL)
    eixo.bar_label(
        barras,
        labels=[
            f"{_milhar(qtd)} ({_pct(prop)})"
            for qtd, prop in zip(tabela["registros"], tabela["proporcao"], strict=True)
        ],
        padding=3,
        fontsize=8,
    )
    eixo.set_title("Combinações de gêneros (rótulos coexistem no mesmo filme)")
    eixo.set_xlabel("Filmes")
    eixo.set_xlim(0, tabela["registros"].max() * 1.25)
    eixo.grid(axis="x", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def distribuicoes_por_rotulo(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    regras = regras_de_fronteira(base)
    fig, eixos = plt.subplots(2, 2, figsize=(12.5, 7.6))

    paineis = [
        (eixos[0, 0], "violence_level", "is_action", "Violência x Ação"),
        (eixos[0, 1], "humor_level", "is_comedy", "Humor x Comédia"),
        (eixos[1, 0], "dialogue_density", "is_romance", "Diálogo x Romance"),
    ]
    for eixo, feature, alvo, titulo in paineis:
        for classe, cor, rotulo in (
            (0, CINZA_CLARO, "Negativo"),
            (1, CORES_ROTULO[alvo], "Positivo"),
        ):
            valores = base.loc[base[alvo] == classe, feature]
            eixo.hist(valores, bins=30, alpha=0.55, color=cor, density=True, label=rotulo)
        corte = regras.get(alvo, {}).get("corte_minimo_positivo")
        if isinstance(corte, (int, float)) and np.isfinite(corte):
            eixo.axvline(float(corte), linestyle="--", color=CINZA, linewidth=1.2)
            eixo.annotate(
                f"corte ≈ {float(corte):.2f}",
                (float(corte), eixo.get_ylim()[1] * 0.92),
                textcoords="offset points",
                xytext=(5, 0),
                fontsize=8,
            )
        eixo.set_title(titulo)
        eixo.set_xlabel(feature)
        eixo.set_ylabel("Densidade")
        eixo.legend(frameon=False, fontsize=8)
        eixo.grid(axis="y", linestyle=":", alpha=0.5)

    eixo = eixos[1, 1]
    taxas = base.groupby("has_romantic_scene")["is_romance"].mean()
    barras = eixo.bar(
        ["Sem cena romântica (0)", "Com cena romântica (1)"],
        taxas.reindex([0, 1]).fillna(0).to_numpy() * 100,
        color=[CINZA_CLARO, ROXO],
        width=0.55,
    )
    eixo.bar_label(barras, fmt="%.1f%%", padding=3, fontsize=9)
    eixo.set_title("Romance só ocorre com cena romântica")
    eixo.set_ylabel("Filmes de romance (%)")
    eixo.set_ylim(0, 100)
    eixo.grid(axis="y", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def correlacao_alvo(base: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    tabela = correlacoes(base)
    valores = tabela.to_numpy(dtype=float)
    fig, eixo = plt.subplots(figsize=(7.4, 5.4))
    imagem = eixo.imshow(valores, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    eixo.set_xticks(range(len(ALVOS)))
    eixo.set_xticklabels([NOMES_ROTULOS[alvo] for alvo in ALVOS])
    eixo.set_yticks(range(len(tabela.index)))
    eixo.set_yticklabels([NOMES_FEATURES.get(nome, nome) for nome in tabela.index])
    for i in range(valores.shape[0]):
        for j in range(valores.shape[1]):
            valor = valores[i, j]
            cor = "white" if abs(valor) > 0.55 else "#1b1b1b"
            eixo.text(
                j,
                i,
                f"{valor:.2f}".replace(".", ","),
                ha="center",
                va="center",
                color=cor,
                fontsize=9,
            )
    eixo.set_title("Correlação de Pearson das features com cada gênero")
    barra = fig.colorbar(imagem, ax=eixo, fraction=0.046, pad=0.04)
    barra.set_label("Correlação")
    return _salvar(fig, destino)


def curvas_roc_pr(y_real: np.ndarray, probabilidade: np.ndarray, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for indice, alvo in enumerate(ALVOS):
        y = y_real[:, indice]
        p = probabilidade[:, indice]
        cor = CORES_ROTULO[alvo]
        fpr, tpr, _ = roc_curve(y, p)
        auc = float(roc_auc_score(y, p))
        eixos[0].plot(
            fpr, tpr, color=cor, linewidth=2, label=f"{NOMES_ROTULOS[alvo]} (AUC {auc:.3f})"
        )
        precisao, revocacao, _ = precision_recall_curve(y, p)
        pr_auc = float(average_precision_score(y, p))
        eixos[1].plot(
            revocacao,
            precisao,
            color=cor,
            linewidth=2,
            label=f"{NOMES_ROTULOS[alvo]} (PR-AUC {pr_auc:.3f})",
        )
        eixos[1].axhline(float(y.mean()), color=cor, linestyle=":", alpha=0.35)

    eixos[0].plot([0, 1], [0, 1], ":", color=CINZA, linewidth=1)
    eixos[0].set_title("Curvas ROC por gênero")
    eixos[0].set_xlabel("Falsos positivos (1 - especificidade)")
    eixos[0].set_ylabel("Verdadeiros positivos (revocação)")
    eixos[1].set_title("Curvas precisão-revocação por gênero")
    eixos[1].set_xlabel("Revocação")
    eixos[1].set_ylabel("Precisão")
    for eixo in eixos:
        eixo.grid(linestyle=":", alpha=0.6)
        eixo.legend(
            frameon=False, fontsize=8, loc="lower right" if eixo is eixos[0] else "upper right"
        )
    return _salvar(fig, destino)


def matrizes_de_confusao(
    y_real: np.ndarray,
    probabilidade: np.ndarray,
    limiar: float,
    destino: Path,
) -> Path:
    _estilo()
    matrizes = matrizes_confusao(y_real, probabilidade, limiar)
    fig, eixos = plt.subplots(1, 3, figsize=(14.5, 4.6))
    for indice, (eixo, alvo) in enumerate(zip(eixos, ALVOS, strict=True)):
        valores = matrizes[indice]
        eixo.imshow(valores, cmap="Blues")
        eixo.set_xticks([0, 1], ["Negativo", "Positivo"])
        eixo.set_yticks([0, 1], ["Negativo", "Positivo"])
        for i in range(2):
            total = int(valores[i].sum())
            for j in range(2):
                valor = int(valores[i, j])
                percentual = valor / total if total else 0.0
                eixo.text(
                    j,
                    i,
                    f"{_milhar(valor)}\n({_pct(percentual)})",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#1b1b1b" if valores[i, j] < valores.max() * 0.6 else "white",
                )
        eixo.set_title(f"{NOMES_ROTULOS[alvo]} (limiar {limiar:.2f})")
        eixo.set_xlabel("Previsto")
        if indice == 0:
            eixo.set_ylabel("Real")
    fig.suptitle("Matrizes de confusão por gênero", fontweight="bold")
    return _salvar(fig, destino)


def metricas_por_limiar(tabela: pd.DataFrame, destino: Path) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(12.6, 4.6))
    for coluna, cor, rotulo in (
        ("macro_f1", VERMELHO, "F1 macro"),
        ("micro_f1", AZUL, "F1 micro"),
        ("subset_accuracy", VERDE, "Subset accuracy"),
    ):
        eixos[0].plot(tabela["limiar"], tabela[coluna], "o-", markersize=3, color=cor, label=rotulo)
    melhor = tabela.loc[tabela["macro_f1"].idxmax()]
    eixos[0].axvline(float(melhor["limiar"]), linestyle="--", color=VERMELHO, alpha=0.6)
    eixos[0].annotate(
        f"máx. F1 macro: {melhor['macro_f1']:.3f}\nlimiar {melhor['limiar']:.2f}",
        (float(melhor["limiar"]), float(melhor["macro_f1"])),
        textcoords="offset points",
        xytext=(8, -32),
        fontsize=8,
    )
    eixos[0].set_title("Métricas agregadas por limiar global")
    eixos[0].set_xlabel("Limiar")
    eixos[0].set_ylabel("Valor")
    eixos[0].set_ylim(-0.02, 1.02)
    eixos[0].legend(frameon=False, fontsize=8)
    eixos[0].grid(linestyle=":", alpha=0.6)

    for indice, alvo in enumerate(ALVOS):
        coluna = f"f1_rotulo_{indice}"
        eixos[1].plot(
            tabela["limiar"],
            tabela[coluna],
            "o-",
            markersize=3,
            color=CORES_ROTULO[alvo],
            label=NOMES_ROTULOS[alvo],
        )
    eixos[1].set_title("F1 por gênero ao longo do limiar")
    eixos[1].set_xlabel("Limiar")
    eixos[1].set_ylabel("F1")
    eixos[1].set_ylim(0, 1.02)
    eixos[1].legend(frameon=False, fontsize=8)
    eixos[1].grid(linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def importancias(
    nativa: pd.Series,
    permutacao: pd.DataFrame,
    destino: Path,
) -> Path:
    _estilo()
    fig, eixos = plt.subplots(1, 2, figsize=(14.5, 5.2))

    topo = nativa.sort_values()
    eixos[0].barh(
        [NOMES_FEATURES.get(nome, nome) for nome in topo.index],
        topo.to_numpy(),
        color=AZUL,
    )
    eixos[0].set_title("Importância nativa do CatBoost")
    eixos[0].set_xlabel("Importância normalizada (soma = 1)")
    eixos[0].tick_params(axis="y", labelsize=8)
    eixos[0].grid(axis="x", linestyle=":", alpha=0.6)

    ordenada = permutacao.sort_values("macro_f1")
    cores = [VERMELHO if valor >= 0 else CINZA for valor in ordenada["macro_f1"]]
    eixos[1].barh(
        [NOMES_FEATURES.get(nome, nome) for nome in ordenada.index],
        ordenada["macro_f1"],
        xerr=ordenada["desvio"],
        color=cores,
        error_kw={"ecolor": CINZA, "capsize": 2, "lw": 0.8},
    )
    eixos[1].axvline(0, color=CINZA, linewidth=0.8)
    eixos[1].set_title("Importância por permutação (queda de F1 macro, teste)")
    eixos[1].set_xlabel("Queda média no F1 macro ao permutar")
    eixos[1].tick_params(axis="y", labelsize=8)
    eixos[1].grid(axis="x", linestyle=":", alpha=0.6)
    return _salvar(fig, destino)


def gerar_todas(
    base: pd.DataFrame,
    y_teste: np.ndarray,
    probabilidade: np.ndarray,
    tabela_limiares: pd.DataFrame,
    importancia_nativa: pd.Series,
    permutacao: pd.DataFrame,
    pasta: Path,
    limiar: float = 0.5,
) -> dict[str, Path]:
    """Gera as oito figuras do relatório."""
    pasta = Path(pasta)
    return {
        "balanceamento": balanceamento_e_cardinalidade(base, pasta / "01_balanceamento.png"),
        "combinacoes": combos_de_rotulos(base, pasta / "02_combinacoes_rotulos.png"),
        "distribuicoes": distribuicoes_por_rotulo(base, pasta / "03_distribuicoes_por_rotulo.png"),
        "correlacoes": correlacao_alvo(base, pasta / "04_correlacao_alvo.png"),
        "curvas": curvas_roc_pr(y_teste, probabilidade, pasta / "05_curvas_roc_pr.png"),
        "matrizes": matrizes_de_confusao(
            y_teste, probabilidade, limiar, pasta / "06_matrizes_confusao.png"
        ),
        "limiares": metricas_por_limiar(tabela_limiares, pasta / "07_metricas_por_limiar.png"),
        "importancias": importancias(importancia_nativa, permutacao, pasta / "08_importancias.png"),
    }
