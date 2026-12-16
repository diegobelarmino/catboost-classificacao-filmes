"""Análise exploratória: rótulos, cardinalidade, combinações e sinais das features."""

from __future__ import annotations

import pandas as pd

from .dados import ALVOS, CATEGORICAS, NOMES_ROTULOS, NUMERICAS, combinacao_rotulos


def balanceamento(base: pd.DataFrame) -> pd.DataFrame:
    """Suporte e proporção de cada gênero."""
    linhas = [
        {
            "rotulo": alvo,
            "nome": NOMES_ROTULOS[alvo],
            "suporte": int(base[alvo].sum()),
            "proporcao": float(base[alvo].mean()),
        }
        for alvo in ALVOS
    ]
    return pd.DataFrame(linhas)


def cardinalidade(base: pd.DataFrame) -> pd.DataFrame:
    """Distribuição da quantidade de gêneros por filme (0 a 3)."""
    quantidades = base[ALVOS].sum(axis=1)
    contagem = quantidades.value_counts().reindex([0, 1, 2, 3], fill_value=0)
    total = len(base)
    return pd.DataFrame(
        {
            "rotulos_por_filme": contagem.index.astype(int),
            "registros": contagem.to_numpy(),
            "proporcao": (contagem.to_numpy() / total),
        }
    )


def combinacoes(base: pd.DataFrame) -> pd.DataFrame:
    """Frequência das 8 combinações possíveis dos três gêneros."""
    combinacao = combinacao_rotulos(base)
    contagem = combinacao.value_counts()
    return (
        pd.DataFrame(
            {
                "combinacao": contagem.index,
                "registros": contagem.to_numpy(),
                "proporcao": contagem.to_numpy() / len(base),
            }
        )
        .sort_values(["registros", "combinacao"], ascending=[False, True])
        .reset_index(drop=True)
    )


def correlacoes(base: pd.DataFrame) -> pd.DataFrame:
    """Correlação de Pearson (ponto-bisserial para binárias) com cada gênero."""
    return base[NUMERICAS + ALVOS].corr().loc[NUMERICAS, ALVOS]


def medias_por_rotulo(base: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Média das numéricas para negativos e positivos de cada gênero."""
    return {alvo: base.groupby(alvo)[NUMERICAS].mean().reindex([0, 1]).T for alvo in ALVOS}


def taxa_por_categoria(base: pd.DataFrame, coluna: str) -> pd.DataFrame:
    """Contagem e taxa de cada gênero por categoria de uma variável categórica."""
    if coluna not in CATEGORICAS:
        raise ValueError(f"Coluna categórica desconhecida: {coluna}")
    grupo = base.groupby(coluna)
    tabela = grupo[ALVOS].mean()
    tabela.insert(0, "registros", grupo.size())
    return tabela.sort_index()


def taxas_categoricas(base: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Taxas dos três gêneros para todas as categóricas."""
    return {coluna: taxa_por_categoria(base, coluna) for coluna in CATEGORICAS}


def regras_de_fronteira(base: pd.DataFrame) -> dict[str, dict[str, float | int | str]]:
    """Descreve os cortes quase determinísticos que geraram os rótulos.

    É diagnóstico da base inteira; o baseline do modelo aprende os cortes só no
    treino para evitar vazamento.
    """
    saida: dict[str, dict[str, float | int | str]] = {}
    for alvo, feature in (
        ("is_action", "violence_level"),
        ("is_comedy", "humor_level"),
    ):
        positivos = base.loc[base[alvo] == 1, feature]
        if positivos.empty:
            saida[alvo] = {"regra": "sem positivos", "variavel": feature}
            continue
        corte = float(positivos.min())
        negativos_acima = int(((base[alvo] == 0) & (base[feature] >= corte)).sum())
        positivos_abaixo = int(((base[alvo] == 1) & (base[feature] < corte)).sum())
        saida[alvo] = {
            "variavel": feature,
            "corte_minimo_positivo": corte,
            "positivos_abaixo_do_corte": positivos_abaixo,
            "negativos_no_mesmo_lado": negativos_acima,
            "regra": f"{feature} >= {corte:.2f}",
        }

    romances = base[base["is_romance"] == 1]
    if romances.empty:
        saida["is_romance"] = {"regra": "sem positivos", "variavel": "dialogue_density"}
    else:
        corte_dialogo = float(romances["dialogue_density"].min())
        positivos_sem_cena = int(
            ((base["is_romance"] == 1) & (base["has_romantic_scene"] == 0)).sum()
        )
        negativos_no_mesmo_lado = int(
            (
                (base["is_romance"] == 0)
                & (base["has_romantic_scene"] == 1)
                & (base["dialogue_density"] >= corte_dialogo)
            ).sum()
        )
        saida["is_romance"] = {
            "variavel": "has_romantic_scene & dialogue_density",
            "corte_minimo_positivo": corte_dialogo,
            "positivos_sem_cena_romantica": positivos_sem_cena,
            "negativos_no_mesmo_lado": negativos_no_mesmo_lado,
            "regra": (f"has_romantic_scene == 1 e dialogue_density >= {corte_dialogo:.2f}"),
        }
    return saida
