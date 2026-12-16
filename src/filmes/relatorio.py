"""Relatório completo do desafio de classificação multirrótulo de filmes."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .avaliacao import (
    baseline_zeros,
    melhor_limiar_por_macro_f1,
    metricas_multilabel,
    metricas_por_rotulo,
    prever_rotulos,
    tabela_limiares,
)
from .dados import (
    ALVOS,
    ARQUIVO_PADRAO,
    NOMES_ROTULOS,
    PREDITORAS,
    carregar,
    resumo,
)
from .features import matriz
from .graficos import gerar_todas
from .modelo import (
    FOLDS,
    ITERACOES,
    SEMENTE,
    THREAD_COUNT,
    Busca,
    Resultado,
    baseline_regras,
    dividir,
    importancia_catboost,
    importancia_permutacao,
    probabilidades,
    treinar_final,
    validar_cruzado,
)
from .perfil import (
    balanceamento,
    cardinalidade,
    combinacoes,
    correlacoes,
    regras_de_fronteira,
    taxas_categoricas,
)

CAMINHO_PADRAO = ARQUIVO_PADRAO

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


def _fixo(valor: float, casas: int = 4) -> str:
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "n/d"
    return f"{valor:.{casas}f}".replace(".", ",")


def _pct(valor: float, casas: int = 2) -> str:
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "n/d"
    return f"{valor * 100:.{casas}f}%".replace(".", ",")


def _pontos_percentuais(valor: float) -> str:
    return f"{valor * 100:.2f} pontos percentuais".replace(".", ",")


def _decimal(valor: float, casas: int = 2) -> str:
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "n/d"
    texto = f"{valor:,.{casas}f}"
    return texto.replace(",", "§").replace(".", ",").replace("§", ".")


def _tabela(cabecalho: list[str], linhas: list[list[str]]) -> str:
    saida = [
        "| " + " | ".join(cabecalho) + " |",
        "| " + " | ".join(["---"] * len(cabecalho)) + " |",
    ]
    saida += ["| " + " | ".join(str(celula) for celula in linha) + " |" for linha in linhas]
    return "\n".join(saida)


def _caminho_relativo(caminho: Path, base: Path) -> str:
    return os.path.relpath(caminho.resolve(), base.resolve()).replace("\\", "/")


def _json_limpo(valor: object) -> object:
    if isinstance(valor, dict):
        return {str(chave): _json_limpo(item) for chave, item in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_json_limpo(item) for item in valor]
    if isinstance(valor, (np.integer,)):
        return int(valor)
    if isinstance(valor, (np.floating, float)):
        return None if math.isnan(float(valor)) or math.isinf(float(valor)) else float(valor)
    if isinstance(valor, (np.bool_,)):
        return bool(valor)
    return valor


def _salvar_extras(
    pasta: Path,
    base: pd.DataFrame,
    busca: Busca,
    resultado: Resultado,
    metricas_teste: dict[str, float],
    por_rotulo: pd.DataFrame,
    piso_zeros: dict[str, float],
    regra: dict[str, object],
    por_rotulo_regra: pd.DataFrame,
    limiares: pd.DataFrame,
    melhor_limiar: dict[str, float],
    importancia_nativa: pd.Series,
    permutacao: pd.DataFrame,
    y_teste: pd.DataFrame,
    probabilidade: np.ndarray,
) -> dict[str, Path]:
    pasta.mkdir(parents=True, exist_ok=True)
    caminho_busca = pasta / "busca_hiperparametros.csv"
    caminho_rotulos = pasta / "metricas_por_rotulo.csv"
    caminho_catboost = pasta / "importancias_catboost.csv"
    caminho_permutacao = pasta / "importancias_permutacao.csv"
    caminho_limiares = pasta / "limiares.csv"
    caminho_predicoes = pasta / "predicoes_teste.csv"
    caminho_metricas = pasta / "metricas.json"

    busca.tabela.to_csv(caminho_busca, index=False)
    por_rotulo.to_csv(caminho_rotulos, index=False)
    importancia_nativa.rename("importancia").to_csv(caminho_catboost, header=True)
    permutacao.to_csv(caminho_permutacao)
    limiares.to_csv(caminho_limiares, index=False)

    previsto = prever_rotulos(probabilidade, 0.5)
    colunas_predicao: dict[str, object] = {}
    for indice, alvo in enumerate(ALVOS):
        colunas_predicao[f"{alvo}_real"] = y_teste[alvo].to_numpy(dtype=int)
        colunas_predicao[f"{alvo}_previsto"] = previsto[:, indice]
        colunas_predicao[f"{alvo}_probabilidade"] = probabilidade[:, indice]
    pd.DataFrame(colunas_predicao).to_csv(caminho_predicoes, index=False)

    conteudo = {
        "dados": {
            "arquivo": ARQUIVO_PADRAO,
            "resumo": resumo(base),
            "preditores": PREDITORAS,
            "alvos": ALVOS,
            "combinacoes": combinacoes(base).to_dict(orient="records"),
            "cardinalidade": cardinalidade(base).to_dict(orient="records"),
            "regras_de_fronteira": regras_de_fronteira(base),
        },
        "modelo": {
            "algoritmo": "CatBoostClassifier",
            "loss_function": "MultiLogloss",
            "resultado": asdict(resultado),
            "busca_cv": {
                "parametros_vencedores": busca.parametros,
                "f1_macro_cv": busca.f1_macro_cv,
                "desvio_f1_macro_cv": busca.desvio_f1_macro_cv,
                "candidatos_avaliados": len(busca.tabela),
                "folds": FOLDS,
                "semente": SEMENTE,
            },
        },
        "avaliacao_teste": {
            "metricas": metricas_teste,
            "metricas_por_rotulo": por_rotulo.to_dict(orient="records"),
            "baseline_zeros": piso_zeros,
            "baseline_regras": {
                "violencia_min": regra["violencia_min"],
                "humor_min": regra["humor_min"],
                "dialogo_min": regra["dialogo_min"],
                "metricas": regra["metricas"],
                "metricas_por_rotulo": por_rotulo_regra.to_dict(orient="records"),
            },
            "melhor_limiar_macro_f1_diagnostico": melhor_limiar,
        },
        "importancias": {
            "catboost": importancia_nativa.to_dict(),
            "permutacao": permutacao.reset_index().to_dict(orient="records"),
        },
        "nota": (
            "Dataset sintético de 2.000 filmes com 3 rótulos multirrótulo, regras de "
            "limiar quase determinísticas e ruído aleatório de rótulo. Os números "
            "descrevem esta base e não devem ser generalizados para catálogo real. "
            "O limiar 0,5 foi mantido; o melhor limiar por F1 macro é diagnóstico."
        ),
    }
    caminho_metricas.write_text(
        json.dumps(_json_limpo(conteudo), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return {
        "busca": caminho_busca,
        "rotulos": caminho_rotulos,
        "catboost": caminho_catboost,
        "permutacao": caminho_permutacao,
        "limiares": caminho_limiares,
        "predicoes": caminho_predicoes,
        "metricas": caminho_metricas,
    }


def gerar_relatorio(
    destino: str | Path = "reports/relatorio.md",
    pasta_figuras: str | Path | None = "reports/figuras",
    dados: str | Path = CAMINHO_PADRAO,
    grade: dict[str, list[object]] | None = None,
    folds: int = FOLDS,
    iteracoes: int = ITERACOES,
    n_repeats: int = 5,
    figuras: bool = True,
    salvar_extras: bool = True,
    thread_count: int = THREAD_COUNT,
) -> Path:
    """Treina, avalia e grava o relatório Markdown e os artefatos."""
    destino = Path(destino)
    base = carregar(dados)
    info = resumo(base)
    bal = balanceamento(base)
    card = cardinalidade(base)
    combos = combinacoes(base)
    corr = correlacoes(base)
    taxas_cat = taxas_categoricas(base)
    regras = regras_de_fronteira(base)

    busca = validar_cruzado(
        base,
        grade=grade,
        folds=folds,
        iteracoes=iteracoes,
        semente=SEMENTE,
        thread_count=thread_count,
    )
    modelo, resultado = treinar_final(
        base,
        depth=busca.melhor_depth,
        learning_rate=busca.melhor_learning_rate,
        iterations=busca.melhor_iteracoes,
        l2_leaf_reg=busca.melhor_l2_leaf_reg,
        boosting_type=busca.melhor_boosting_type,
        semente=SEMENTE,
        thread_count=thread_count,
    )

    treino, teste = dividir(base)
    X_teste, y_teste = matriz(teste)
    y_array = y_teste.to_numpy(dtype=int)
    probabilidade = probabilidades(modelo, X_teste)
    metricas_teste = metricas_multilabel(y_array, probabilidade, 0.5)
    por_rotulo = metricas_por_rotulo(y_array, probabilidade, 0.5, ALVOS)
    piso_zeros = baseline_zeros(y_array)
    regra = baseline_regras(treino, teste)
    metricas_regra = regra["metricas"]
    por_rotulo_regra = metricas_por_rotulo(
        y_array,
        regra["previsoes"].to_numpy(dtype=float),
        0.5,
        ALVOS,
    )
    limiares = tabela_limiares(y_array, probabilidade)
    melhor_limiar = melhor_limiar_por_macro_f1(y_array, probabilidade)
    importancia_nativa = importancia_catboost(modelo)
    permutacao = importancia_permutacao(
        modelo,
        X_teste,
        y_teste,
        n_repeats=n_repeats,
        semente=SEMENTE,
    )

    figuras_salvas: dict[str, Path] = {}
    if figuras and pasta_figuras is not None:
        figuras_salvas = gerar_todas(
            base=base,
            y_teste=y_array,
            probabilidade=probabilidade,
            tabela_limiares=limiares,
            importancia_nativa=importancia_nativa,
            permutacao=permutacao,
            pasta=Path(pasta_figuras),
            limiar=resultado.limiar,
        )

    extras: dict[str, Path] = {}
    if salvar_extras:
        extras = _salvar_extras(
            destino.parent,
            base=base,
            busca=busca,
            resultado=resultado,
            metricas_teste=metricas_teste,
            por_rotulo=por_rotulo,
            piso_zeros=piso_zeros,
            regra=regra,
            por_rotulo_regra=por_rotulo_regra,
            limiares=limiares,
            melhor_limiar=melhor_limiar,
            importancia_nativa=importancia_nativa,
            permutacao=permutacao,
            y_teste=y_teste,
            probabilidade=probabilidade,
        )

    diff_f1 = resultado.f1_macro - float(metricas_regra["f1_macro"])
    diff_subset = resultado.subset_accuracy - float(metricas_regra["subset_accuracy"])
    if diff_f1 >= 0:
        comparativo_f1 = f"supera a regra em {_fixo(diff_f1)} de F1 macro"
    else:
        comparativo_f1 = f"fica {_fixo(abs(diff_f1))} abaixo da regra em F1 macro"
    if diff_subset >= 0:
        comparativo_subset = (
            f"supera a regra em {_pontos_percentuais(diff_subset)} de subset accuracy"
        )
    else:
        comparativo_subset = (
            f"fica {_pontos_percentuais(abs(diff_subset))} abaixo da regra em subset accuracy"
        )

    partes: list[str] = []
    adicionar = partes.append

    adicionar("# Classificação multirrótulo de gêneros de filmes com CatBoost\n")
    adicionar(
        "Modelo de classificação **multirrótulo** com `CatBoostClassifier` para prever três "
        "gêneros que podem coexistir no mesmo filme: **ação** (`is_action`), **comédia** "
        "(`is_comedy`) e **romance** (`is_romance`). Dataset do desafio da jornada de IA "
        "da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-ensemble-catboost"
        "?module_slug=desafio-cat-boost): 2.000 filmes, 10 variáveis preditoras e 3 alvos "
        "binários. Todas as features disponíveis foram mantidas.\n"
    )

    # ------------------------------------------------------------- Resumo
    adicionar("## Resumo executivo\n")
    adicionar(
        _tabela(
            ["Item", "Resultado"],
            [
                [
                    "Base",
                    f"{_milhar(info['registros'])} filmes "
                    f"({_milhar(len(treino))} treino / {_milhar(len(teste))} teste), "
                    f"{info['preditores']} preditoras e {info['alvos']} alvos",
                ],
                [
                    "Rótulos",
                    "; ".join(
                        f"{linha['nome']}: {_milhar(linha['suporte'])} ({_pct(linha['proporcao'])})"
                        for _, linha in bal.iterrows()
                    ),
                ],
                [
                    "Estrutura multirrótulo",
                    f"{_milhar(info['filmes_sem_rotulo'])} filmes sem gênero "
                    f"({_pct(info['filmes_sem_rotulo'] / info['registros'])}); "
                    f"{_pct(info['filmes_multirrotulo'] / info['registros'])} com 2 ou 3; "
                    f"{_fixo(info['rotulos_por_filme'], 3)} rótulos por filme em média",
                ],
                [
                    "CatBoost escolhido",
                    f"MultiLogloss; depth {resultado.depth}; learning_rate "
                    f"{_fixo(resultado.learning_rate, 2)}; {resultado.iterations} iterações; "
                    f"l2_leaf_reg {_fixo(resultado.l2_leaf_reg, 2)}; boosting "
                    f"{resultado.boosting_type}; limiar {_fixo(resultado.limiar, 2)}",
                ],
                [
                    "F1 macro (validação cruzada 3-fold)",
                    f"{_fixo(busca.f1_macro_cv)} ± {_fixo(busca.desvio_f1_macro_cv)}",
                ],
                ["F1 macro (teste, limiar 0,50)", f"**{_fixo(resultado.f1_macro)}**"],
                ["F1 micro (teste)", _fixo(resultado.f1_micro)],
                ["Subset accuracy (teste)", f"**{_pct(resultado.subset_accuracy)}**"],
                ["Hamming loss (teste)", _fixo(resultado.hamming_loss)],
                [
                    "Precisão / revocação macro (teste)",
                    f"{_pct(resultado.precisao_macro)} / {_pct(resultado.revocacao_macro)}",
                ],
                [
                    "ROC-AUC macro / PR-AUC macro (teste)",
                    f"{_fixo(resultado.roc_auc_macro)} / {_fixo(resultado.pr_auc_macro)}",
                ],
                [
                    "Baseline: prever 0 nos três gêneros",
                    f"subset accuracy {_pct(piso_zeros['subset_accuracy'])}, "
                    f"F1 macro {_fixo(piso_zeros['f1_macro'])}, "
                    f"hamming {_fixo(piso_zeros['hamming_loss'])}",
                ],
                [
                    "Baseline: regras de limiar (aprendidas no treino)",
                    f"subset accuracy {_pct(metricas_regra['subset_accuracy'])}, "
                    f"F1 macro {_fixo(metricas_regra['f1_macro'])}, "
                    f"F1 micro {_fixo(metricas_regra['f1_micro'])}",
                ],
            ],
        )
    )
    adicionar("")
    adicionar(
        "> **Achado que muda a leitura:** o dataset é sintético e os gêneros seguem regras "
        "quase determinísticas: **ação** aparece quando `violence_level` passa de ~7,01; "
        "**comédia** quando `humor_level` passa de ~7,01; **romance** exige "
        "`has_romantic_scene = 1` e `dialogue_density` acima de ~3,01. Cerca de 3%–4% dos "
        "rótulos em cada gênero são flips aleatórios (~211 decisões de 6.000), então existe "
        "um teto de Bayes e uma regra simples já o alcança: no teste, as regras aprendidas "
        "só no treino atingem subset accuracy "
        f"{_pct(metricas_regra['subset_accuracy'])} e F1 macro "
        f"{_fixo(metricas_regra['f1_macro'])}. O CatBoost atinge "
        f"{_pct(resultado.subset_accuracy)} e {_fixo(resultado.f1_macro)}: "
        f"{comparativo_subset} e {comparativo_f1}. As métricas altas confirmam que o "
        "pipeline aprendeu o problema, mas **não** que as features 'de cinema' têm "
        "significado causal — `explosions_count`, duração, elenco, superestrelas, trilha e "
        "fama do diretor são praticamente ruído neste gerador.\n"
    )

    # -------------------------------------------------- Dados e qualidade
    adicionar("## 1. Dados e qualidade\n")
    adicionar(
        _tabela(
            ["Item", "Valor"],
            [
                ["Arquivo", f"`{ARQUIVO_PADRAO}`"],
                ["Dimensões", f"{_milhar(info['registros'])} × {info['colunas']} colunas"],
                [
                    "Colunas",
                    f"{info['preditores']} preditoras (8 numéricas/binárias + 2 categóricas) "
                    f"+ {info['alvos']} alvos binários",
                ],
                ["Valores ausentes", _milhar(info["nulos"])],
                ["Duplicatas", _milhar(info["duplicados"])],
                [
                    "Faixas numéricas",
                    f"duração {int(base['duration_minutes'].min())}–"
                    f"{int(base['duration_minutes'].max())} min; elenco "
                    f"{int(base['cast_count'].min())}–{int(base['cast_count'].max())}; "
                    f"explosões {int(base['explosions_count'].min())}–"
                    f"{int(base['explosions_count'].max())}; diálogo "
                    f"{_fixo(base['dialogue_density'].min(), 2)}–"
                    f"{_fixo(base['dialogue_density'].max(), 2)}; humor "
                    f"{_fixo(base['humor_level'].min(), 2)}–{_fixo(base['humor_level'].max(), 2)}; "
                    f"violência {_fixo(base['violence_level'].min(), 2)}–"
                    f"{_fixo(base['violence_level'].max(), 2)}",
                ],
                [
                    "Categóricas",
                    "music_style: "
                    + ", ".join(sorted(base["music_style"].unique()))
                    + "; director_fame: "
                    + ", ".join(sorted(base["director_fame"].unique())),
                ],
                [
                    "Binárias",
                    "has_superstars: "
                    f"{int(base['has_superstars'].sum())} positivos; "
                    "has_romantic_scene: "
                    f"{int(base['has_romantic_scene'].sum())} positivos",
                ],
            ],
        )
    )
    adicionar("")
    adicionar(
        "Não há nulos nem duplicatas e todos os domínios passam na validação. Nenhuma linha "
        "ou coluna foi descartada: o enunciado exige usar todas as features disponíveis, e "
        "as seis variáveis sem sinal aparente (duração, elenco, superestrelas, explosões, "
        "trilha e fama do diretor) permanecem no modelo e são avaliadas na seção de "
        "importância.\n"
    )

    # ------------------------------------------------------ EDA
    adicionar("## 2. Análise exploratória\n")
    adicionar("### 2.1 Estrutura multirrótulo\n")
    linhas_card = [
        [
            str(int(linha["rotulos_por_filme"])),
            _milhar(linha["registros"]),
            _pct(linha["proporcao"]),
        ]
        for _, linha in card.iterrows()
    ]
    adicionar(_tabela(["Gêneros no filme", "Registros", "Proporção"], linhas_card))
    adicionar("")
    linhas_comb = [
        [
            "Sem gênero"
            if linha["combinacao"] == "nenhum"
            else "+".join(NOMES_ROTULOS[f"is_{parte}"] for parte in linha["combinacao"].split("+")),
            _milhar(linha["registros"]),
            _pct(linha["proporcao"]),
        ]
        for _, linha in combos.iterrows()
    ]
    adicionar(_tabela(["Combinação", "Registros", "Proporção"], linhas_comb))
    adicionar("")
    correlacao_alvos = base[ALVOS].corr()
    adicionar(
        _tabela(
            ["Correlação entre rótulos"] + [NOMES_ROTULOS[alvo] for alvo in ALVOS],
            [
                [
                    NOMES_ROTULOS[alvo],
                    *[_fixo(correlacao_alvos.loc[alvo, outro], 3) for outro in ALVOS],
                ]
                for alvo in ALVOS
            ],
        )
    )
    adicionar("")
    adicionar(
        f"A maioria dos filmes tem 0 gênero ({_pct(card.loc[0, 'proporcao'])}) ou 1 gênero; "
        f"{_pct(info['filmes_multirrotulo'] / info['registros'])} têm 2 ou 3. As correlações "
        "entre os rótulos são próximas de zero, então os gêneros são praticamente "
        "independentes no gerador — um cenário de classificação multirrótulo, não de "
        "multiclasse. As figuras `figuras/01_balanceamento.png` e "
        "`figuras/02_combinacoes_rotulos.png` mostram a distribuição.\n"
    )

    adicionar("### 2.2 Features numéricas: correlação e separação\n")
    linhas_corr = []
    for nome, linha in corr.iterrows():
        linhas_corr.append(
            [
                NOMES_FEATURES.get(str(nome), str(nome)),
                _fixo(float(linha["is_action"]), 3),
                _fixo(float(linha["is_comedy"]), 3),
                _fixo(float(linha["is_romance"]), 3),
            ]
        )
    adicionar(
        _tabela(
            ["Feature", "Ação", "Comédia", "Romance"],
            linhas_corr,
        )
    )
    adicionar("")
    adicionar(
        "A tabela de correlação (Pearson; ponto-bisserial para as binárias) é um retrato "
        "quase perfeito do gerador: `violence_level` correlaciona 0,748 com ação; "
        "`humor_level` correlaciona 0,736 com comédia; `dialogue_density` (0,431) e "
        "`has_romantic_scene` (0,509) correlacionam com romance. As outras seis features "
        "ficam perto de zero nos três gêneros. Em particular, **`explosions_count` não "
        "prediz ação** (correlação -0,012) e **`has_superstars` não prediz ação** (0,031), "
        "apesar do nome. As figuras `figuras/03_distribuicoes_por_rotulo.png` e "
        "`figuras/04_correlacao_alvo.png` detalham esse padrão.\n"
    )

    adicionar("### 2.3 Categóricas: trilha sonora e fama do diretor\n")
    for coluna, titulo in (("music_style", "Trilha sonora"), ("director_fame", "Fama do diretor")):
        tabela = taxas_cat[coluna]
        linhas_cat = [
            [
                str(indice),
                _milhar(linha["registros"]),
                _pct(linha["is_action"]),
                _pct(linha["is_comedy"]),
                _pct(linha["is_romance"]),
            ]
            for indice, linha in tabela.iterrows()
        ]
        adicionar(f"**{titulo}**\n")
        adicionar(
            _tabela(
                ["Categoria", "Registros", "Taxa de ação", "Taxa de comédia", "Taxa de romance"],
                linhas_cat,
            )
        )
        adicionar("")
    adicionar(
        "As taxas por categoria oscilam pouco em torno das taxas globais (ação 27,9%, "
        "comédia 26,7%, romance 20,0%), sem direção consistente. São features mantidas "
        "por exigência do enunciado, mas sem sinal preditivo relevante nesta base.\n"
    )

    adicionar("### 2.4 Regras de fronteira e ruído de rótulo\n")
    linhas_regras = []
    for alvo in ALVOS:
        regra_atual = regras.get(alvo, {})
        if "corte_minimo_positivo" in regra_atual:
            linhas_regras.append(
                [
                    NOMES_ROTULOS[alvo],
                    f"`{regra_atual['regra']}`",
                    _milhar(regra_atual.get("positivos_abaixo_do_corte", 0)),
                    _milhar(regra_atual.get("negativos_no_mesmo_lado", 0)),
                ]
            )
        else:
            linhas_regras.append(
                [
                    NOMES_ROTULOS[alvo],
                    str(regra_atual.get("regra", "n/d")),
                    _milhar(regra_atual.get("positivos_sem_cena_romantica", 0)),
                    _milhar(regra_atual.get("negativos_no_mesmo_lado", 0)),
                ]
            )
    adicionar(
        _tabela(
            [
                "Gênero",
                "Regra observada na base inteira",
                "Positivos fora da regra",
                "Negativos dentro da regra",
            ],
            linhas_regras,
        )
    )
    adicionar("")
    adicionar(
        "Os cortes são quase determinísticos: nenhum positivo cai abaixo do corte em ação e "
        "comédia, e não há romance sem cena romântica. Os negativos que estão dentro da "
        "regra (61 em ação, 67 em comédia, 83 em romance; ~3,5% das decisões de rótulo) são "
        "incompatíveis com as features e se comportam como **flips aleatórios** — as "
        "correlações entre eles são próximas de zero e apenas 6 filmes têm dois flips. "
        "Nenhum modelo pode prever o flip; o teto é prever positivo em toda a região da "
        "regra, o que a seção 5 explora com um baseline aprendido só no treino.\n"
    )

    # ------------------------------------------------------ Metodologia
    adicionar("## 3. Preparação e metodologia\n")
    adicionar(
        "\n".join(
            [
                "- **Features:** as 10 variáveis do enunciado — 8 numéricas/binárias e 2 "
                "categóricas (`music_style`, `director_fame`). Nenhuma foi descartada.",
                "- **CatBoost nativo:** `cat_features=['music_style', 'director_fame']`; "
                "CatBoost trata categóricas com target statistics/combinações, então não há "
                "one-hot nem padronização. A matriz de entrada tem 10 colunas.",
                "- **Multirrótulo:** o alvo é uma matriz 1600 × 3 (ação, comédia, romance) e "
                "a perda é `MultiLogloss`; o modelo devolve uma probabilidade por gênero e "
                "cada uma é comparada ao limiar 0,5. Gêneros podem ser previstos juntos.",
                "- **Divisão:** holdout estratificado 80% treino / 20% teste "
                "(`random_state=42`), usando a combinação dos três rótulos como estrato "
                "(8 combinações). A validação cruzada usa `StratifiedKFold(3)` dentro do "
                "treino.",
                "- **Busca de hiperparâmetros:** grade pequena com 4 combinações: `depth` "
                "∈ {4, 6} × `learning_rate` ∈ {0,08, 0,12}; 300 iterações, `l2_leaf_reg=3`, "
                "`boosting_type='Plain'`, semente 42, 4 threads. A métrica de seleção é o "
                "**F1 macro** (peso igual para os três gêneros).",
                "- **Avaliação final:** uma única passada no teste com limiar 0,5. Métricas: "
                "subset accuracy (filme exatamente certo nos três gêneros), hamming loss "
                "(fração de decisões erradas), F1 micro/macro, precisão/revocação macro, "
                "ROC-AUC macro e PR-AUC macro, além de precisão, revocação, especificidade "
                "e F1 por gênero.",
                "- **Baselines:** (a) prever 0 nos três gêneros; (b) regra de limiar com "
                "cortes estimados **somente no treino** (mínimo positivo de violência, "
                "humor e densidade de diálogo em romance com cena romântica).",
                "- **Interpretabilidade:** importância nativa do CatBoost e importância por "
                "permutação no teste (queda de F1 macro e por gênero), que mede contribuição "
                "preditiva real sem one-hot.",
                "- **Limiar:** 0,5 é o padrão técnico; a tabela e o gráfico de limiares "
                "mostram o trade-off. O melhor limiar por F1 macro no teste é diagnóstico, "
                "não critério de escolha do modelo.",
            ]
        )
        + "\n"
    )

    # ---------------------------------------------- Seleção CV
    adicionar("## 4. Seleção do modelo (validação cruzada)\n")
    linhas_grade = []
    for _, linha in busca.tabela.iterrows():
        linhas_grade.append(
            [
                str(int(linha["posicao"])),
                str(int(linha["profundidade"])),
                _fixo(float(linha["taxa_aprendizado"]), 2),
                str(int(linha["iteracoes"])),
                _fixo(float(linha["f1_macro_cv"])),
                _fixo(float(linha["desvio_macro"])),
                _pct(float(linha["subset_accuracy_cv"])),
                _fixo(float(linha["hamming_loss_cv"])),
                _fixo(float(linha["tempo_medio_s"]), 1),
            ]
        )
    adicionar(
        _tabela(
            [
                "Posição",
                "Profundidade",
                "Learning rate",
                "Iterações",
                "F1 macro CV",
                "Desvio",
                "Subset acc. CV",
                "Hamming CV",
                "Tempo médio (s)",
            ],
            linhas_grade,
        )
    )
    adicionar("")
    adicionar(
        f"Melhor combinação: `depth={busca.melhor_depth}`, "
        f"`learning_rate={_fixo(busca.melhor_learning_rate, 2)}`, "
        f"{busca.melhor_iteracoes} iterações. F1 macro de validação cruzada: "
        f"**{_fixo(busca.f1_macro_cv)} ± {_fixo(busca.desvio_f1_macro_cv)}** "
        f"({len(busca.tabela)} candidatos em 3 folds; tabela completa em "
        "`reports/busca_hiperparametros.csv`).\n"
    )
    adicionar(
        "A diferença entre as quatro combinações é pequena: a fronteira do problema é "
        "quase determinística e qualquer árvore com profundidade 4–6 aprende os cortes. "
        "A busca serve para escolher uma configuração reprodutível, não para sugerir ganho "
        "grande de otimização. O treino completo de 300 iterações leva dezenas de segundos "
        "em CPU; `boosting_type='Plain'` foi escolhido por ser mais rápido que `Ordered` "
        "com desempenho praticamente igual neste tamanho.\n"
    )

    # ---------------------------------------------- Avaliação final
    adicionar("## 5. Avaliação final no conjunto de teste\n")
    linhas_metricas = [
        [
            "Subset accuracy (filme exato)",
            _pct(resultado.subset_accuracy),
            _pct(piso_zeros["subset_accuracy"]),
            _pct(metricas_regra["subset_accuracy"]),
        ],
        [
            "Hamming loss",
            _fixo(resultado.hamming_loss),
            _fixo(piso_zeros["hamming_loss"]),
            _fixo(metricas_regra["hamming_loss"]),
        ],
        [
            "F1 micro",
            _fixo(resultado.f1_micro),
            _fixo(piso_zeros["f1_micro"]),
            _fixo(metricas_regra["f1_micro"]),
        ],
        [
            "F1 macro",
            _fixo(resultado.f1_macro),
            _fixo(piso_zeros["f1_macro"]),
            _fixo(metricas_regra["f1_macro"]),
        ],
        [
            "Precisão macro",
            _pct(resultado.precisao_macro),
            _pct(piso_zeros["precisao_macro"]),
            _pct(metricas_regra["precisao_macro"]),
        ],
        [
            "Revocação macro",
            _pct(resultado.revocacao_macro),
            _pct(piso_zeros["revocacao_macro"]),
            _pct(metricas_regra["revocacao_macro"]),
        ],
        [
            "ROC-AUC macro",
            _fixo(resultado.roc_auc_macro),
            _fixo(piso_zeros["roc_auc_macro"]),
            "—",
        ],
        [
            "PR-AUC macro",
            _fixo(resultado.pr_auc_macro),
            _fixo(piso_zeros["pr_auc_macro"]),
            "—",
        ],
    ]
    adicionar(
        _tabela(
            [
                "Métrica",
                "CatBoost (teste, limiar 0,50)",
                "Baseline: prever 0",
                "Baseline: regras do treino",
            ],
            linhas_metricas,
        )
    )
    adicionar("")
    adicionar(
        _tabela(
            [
                "Gênero",
                "Suporte",
                "Previstos",
                "TP",
                "FP",
                "FN",
                "TN",
                "Precisão",
                "Revocação",
                "F1",
                "Especificidade",
                "ROC-AUC",
                "PR-AUC",
            ],
            [
                [
                    NOMES_ROTULOS[str(linha["alvo"])],
                    _milhar(linha["suporte"]),
                    _milhar(linha["previstos"]),
                    _milhar(linha["tp"]),
                    _milhar(linha["fp"]),
                    _milhar(linha["fn"]),
                    _milhar(linha["tn"]),
                    _pct(linha["precisao"]),
                    _pct(linha["revocacao"]),
                    _fixo(linha["f1"]),
                    _pct(linha["especificidade"]),
                    _fixo(linha["roc_auc"]),
                    _fixo(linha["pr_auc"]),
                ]
                for _, linha in por_rotulo.iterrows()
            ],
        )
    )
    adicionar("")
    adicionar(
        f"No teste de {_milhar(len(teste))} filmes, o CatBoost acerta os três gêneros em "
        f"{_pct(resultado.subset_accuracy)} dos casos e erra {_fixo(resultado.hamming_loss)} "
        "das decisões de gênero (hamming loss). A revocação macro é "
        f"{_pct(resultado.revocacao_macro)}: o modelo quase nunca deixa de marcar um gênero "
        "presente, ao custo de marcar gêneros a mais na região de fronteira (precisão macro "
        f"{_pct(resultado.precisao_macro)}). O baseline 'prever 0' acerta "
        f"{_pct(piso_zeros['subset_accuracy'])} porque 42% dos filmes não têm gênero, mas "
        "tem F1 macro zero; o baseline de regras aprendido no treino atinge "
        f"{_pct(metricas_regra['subset_accuracy'])} de subset accuracy e "
        f"{_fixo(metricas_regra['f1_macro'])} de F1 macro.\n"
    )
    adicionar(
        "A comparação por gênero com a regra (F1): "
        + "; ".join(
            f"{NOMES_ROTULOS[str(linha['alvo'])]} {_fixo(linha['f1'])} vs "
            f"{_fixo(linha_regra['f1'])}"
            for (_, linha), (_, linha_regra) in zip(
                por_rotulo.iterrows(), por_rotulo_regra.iterrows(), strict=True
            )
        )
        + ". As duas abordagens erram basicamente os mesmos rótulos ruidosos; a regra é "
        "mais transparente, enquanto o CatBoost é mais flexível para dados reais futuros.\n"
    )

    adicionar("### 5.1 Curvas, matrizes e trade-off de limiar\n")
    adicionar(
        "As curvas ROC e precisão-revocação por gênero estão em "
        "`figuras/05_curvas_roc_pr.png`; as matrizes de confusão em "
        "`figuras/06_matrizes_confusao.png`. O limiar global que maximiza o F1 macro no "
        f"teste é {_fixo(melhor_limiar['limiar'], 2)} (F1 macro "
        f"{_fixo(melhor_limiar['macro_f1'])}, subset accuracy "
        f"{_pct(melhor_limiar['subset_accuracy'])}, hamming "
        f"{_fixo(melhor_limiar['hamming_loss'])}), apenas como diagnóstico; o modelo "
        "avaliado usa 0,50 de forma consistente com a validação cruzada. A figura "
        "`figuras/07_metricas_por_limiar.png` mostra o trade-off.\n"
    )
    limiares_exibir = limiares[limiares["limiar"].isin([0.30, 0.40, 0.50, 0.60, 0.70])]
    linhas_lim = [
        [
            _fixo(linha["limiar"], 2),
            _fixo(linha["macro_f1"]),
            _fixo(linha["micro_f1"]),
            _pct(linha["subset_accuracy"]),
            _fixo(linha["hamming_loss"]),
            _fixo(linha["f1_rotulo_0"]),
            _fixo(linha["f1_rotulo_1"]),
            _fixo(linha["f1_rotulo_2"]),
        ]
        for _, linha in limiares_exibir.iterrows()
    ]
    adicionar(
        _tabela(
            [
                "Limiar",
                "F1 macro",
                "F1 micro",
                "Subset acc.",
                "Hamming",
                "F1 ação",
                "F1 comédia",
                "F1 romance",
            ],
            linhas_lim,
        )
    )
    adicionar("")
    adicionar(
        f"A cardinalidade média real é {_fixo(resultado.cardinalidade_real, 3)} gêneros por "
        f"filme e a prevista é {_fixo(resultado.cardinalidade_prevista, 3)}. A taxa de "
        f"filmes sem nenhum gênero é {_pct(resultado.taxa_sem_rotulo_real)} no real e "
        f"{_pct(resultado.taxa_sem_rotulo_prevista)} no previsto: o modelo prefere marcar "
        "gênero a mais a deixar de marcar um gênero presente, comportamento coerente com o "
        "ruído de rótulo e com o limiar 0,5.\n"
    )

    # ---------------------------------------------- Interpretação
    adicionar("## 6. Interpretação do modelo\n")
    adicionar("### 6.1 Importância das features\n")
    linhas_nativa = [
        [NOMES_FEATURES.get(str(nome), str(nome)), _fixo(float(valor), 4)]
        for nome, valor in importancia_nativa.items()
    ]
    adicionar(_tabela(["Feature", "Importância nativa normalizada (soma = 1)"], linhas_nativa))
    adicionar("")
    linhas_perm = [
        [
            NOMES_FEATURES.get(str(nome), str(nome)),
            _fixo(float(linha["macro_f1"]), 4),
            _fixo(float(linha["desvio"]), 4),
            _fixo(float(linha["is_action"]), 4),
            _fixo(float(linha["is_comedy"]), 4),
            _fixo(float(linha["is_romance"]), 4),
        ]
        for nome, linha in permutacao.iterrows()
    ]
    adicionar(
        _tabela(
            [
                "Feature",
                "Queda F1 macro",
                "Desvio",
                "Queda F1 ação",
                "Queda F1 comédia",
                "Queda F1 romance",
            ],
            linhas_perm,
        )
    )
    adicionar("")
    top_perm = ", ".join(
        f"`{nome}` ({_fixo(float(valor), 3)})"
        for nome, valor in permutacao["macro_f1"].head(4).items()
    )
    adicionar(
        "A figura `figuras/08_importancias.png` compara a importância nativa do CatBoost com "
        f"a permutação no teste. As features que mais derrubam o F1 macro ao serem "
        f"permutadas são: {top_perm}. A tabela por gênero mostra a especialização: "
        "`violence_level` para ação, `humor_level` para comédia e `dialogue_density` + "
        "`has_romantic_scene` para romance. As seis features restantes têm queda "
        "praticamente nula (ou negativa, ruído de permutação), confirmando que foram "
        "mantidas por requisito, não por sinal. A importância nativa do CatBoost distribui "
        "algum peso entre variáveis correlacionadas/ruído, por isso a permutação é a "
        "leitura mais confiável.\n"
    )

    adicionar("### 6.2 O que o modelo aprendeu: regras de limiar, não 'gramática' de cinema\n")
    adicionar(
        f"O baseline de regras usa apenas três condições derivadas do treino: "
        f"`violence_level >= {_fixo(float(regra['violencia_min']), 2)}` para ação, "
        f"`humor_level >= {_fixo(float(regra['humor_min']), 2)}` para comédia e "
        f"`has_romantic_scene == 1 e dialogue_density >= "
        f"{_fixo(float(regra['dialogo_min']), 2)}` para romance. No teste ele obtém "
        f"subset accuracy {_pct(metricas_regra['subset_accuracy'])}, hamming loss "
        f"{_fixo(metricas_regra['hamming_loss'])}, F1 macro "
        f"{_fixo(metricas_regra['f1_macro'])} e F1 micro "
        f"{_fixo(metricas_regra['f1_micro'])}. O CatBoost fica em "
        f"{_pct(resultado.subset_accuracy)} / {_fixo(resultado.hamming_loss)} / "
        f"{_fixo(resultado.f1_macro)} / {_fixo(resultado.f1_micro)} — ou seja, "
        f"{comparativo_subset} e {comparativo_f1}. A diferença entre os dois é pequena "
        "porque o teto é imposto pelos flips de rótulo: nenhuma combinação de features "
        "consegue distinguir o flip aleatório. Em um problema real, esse teste de baseline "
        "seria obrigatório antes de adotar um modelo mais caro; aqui ele revela que a "
        "maior parte do desempenho vem de duas ou três features, não das dez.\n"
    )

    adicionar("### 6.3 Multirrótulo, combinações e limitações estatísticas\n")
    adicionar(
        "Os gêneros são quase independentes e podem coexistir: "
        f"{_milhar(info['filmes_multirrotulo'])} filmes têm 2 ou 3 gêneros na base. "
        "O `MultiLogloss` compartilha árvores entre os "
        "três alvos, o que ajuda quando há padrões comuns, mas aqui os alvos têm fronteiras "
        "separadas. As combinações mais raras (os 3 gêneros juntos têm só 24 filmes; no "
        "teste, poucos casos) têm estimativas por combinação instáveis, então o relatório "
        "prioriza métricas por gênero e agregadas. O teste tem apenas 400 filmes: "
        "intervalos de confiança seriam largos e não foram calculados; diferenças de 1–2 "
        "pontos percentuais entre CatBoost e regra não devem ser interpretadas como "
        "superioridade robusta. Não há atributos demográficos sensíveis nas features, mas "
        "`cast_count`, `has_superstars` e `director_fame` podem ser proxies de poder "
        "comercial; em uso real, isso exige auditoria de viés e de impacto.\n"
    )

    # ---------------------------------------------- Limitações
    adicionar("## 7. Limitações e recomendações\n")
    adicionar(
        "\n".join(
            [
                "- **Dados sintéticos:** as regras de limiar e os flips aleatórios são "
                "artefatos do gerador do desafio. O desempenho não deve ser generalizado "
                "para catálogos reais de filmes.",
                "- **Ruído de rótulo:** ~3–4% por gênero são incompatíveis com as features. "
                "Isso cria um teto de Bayes (~89,5–90% de subset accuracy) que o modelo já "
                "alcança; mais capacidade de modelo não resolve o ruído.",
                "- **Features nominais sem sinal:** duração, elenco, superestrelas, "
                "explosões, trilha e fama do diretor são praticamente ruído nesta base. "
                "As duas últimas são categóricas nominais; CatBoost as usa, mas sem ganho "
                "relevante.",
                "- **`explosions_count` não prevê ação:** uma surpresa de EDA importante; "
                "não assumir que nomes de colunas correspondem ao processo gerador.",
                "- **Avaliação única:** holdout aleatório de 400 filmes, uma única semente. "
                "Não há validação temporal, externa nem intervalos de confiança; a "
                "estratificação preserva as 8 combinações, mas as mais raras têm poucos "
                "casos.",
                "- **Grade pequena:** 4 combinações em 3 folds. CatBoost tem muitos "
                "hiperparâmetros; o objetivo foi validar o pipeline completo, não esgotar "
                "a busca. A conclusão de teto não muda com ajuste fino.",
                "- **Limiar 0,5 sem custo de negócio:** sem custos de falso positivo "
                "(rotular gênero a mais) e falso negativo (esconder gênero), o limiar "
                "ótimo é indefinido. Calibre probabilidades (Platt/isotônica) e escolha o "
                "limiar por custo ou capacidade de catálogo.",
                "- **Baseline de regras:** as regras são aprendidas só no treino, mas a "
                "forma das regras foi inspirada na EDA da base inteira; em um projeto "
                "produtivo, a definição da família de regras deve ser feita antes do teste.",
                "- **Fairness e uso responsável:** sem atributos demográficos, mas com "
                "proxies de celebridade/elenco e risco de estereótipos de gênero "
                "cinematográfico; usar apenas com revisão humana e auditoria.",
                "- **Próximos passos:** validar em dados reais rotulados, comparar com "
                "regressão logística/árvore única (baselines mais simples), calibrar "
                "probabilidades, reportar intervalos de confiança e explicar decisões "
                "individuais com SHAP ou contribuições do CatBoost.\n",
            ]
        )
    )

    # ---------------------------------------------- Reprodutibilidade
    adicionar("## 8. Reprodutibilidade\n")
    adicionar(
        "```bash\n"
        "python -m venv .venv\n"
        ".venv\\Scripts\\activate\n"
        'pip install -e ".[dev,notebook]"\n'
        "filmes resumo\n"
        "filmes treinar\n"
        "filmes relatorio\n"
        "filmes prever --duracao 130 --elenco 12 --superestrelas 1 --explosoes 2 "
        "--trilha orchestral --fama-diretor high --densidade-dialogo 4.0 "
        "--cena-romantica 1 --humor 8.5 --violencia 8.5\n"
        "pytest\n"
        "ruff check .\n"
        "```\n"
    )
    adicionar(
        "Artefatos gerados: `reports/relatorio.md`, `reports/metricas.json`, "
        "`reports/busca_hiperparametros.csv`, `reports/metricas_por_rotulo.csv`, "
        "`reports/importancias_catboost.csv`, `reports/importancias_permutacao.csv`, "
        "`reports/limiares.csv`, `reports/predicoes_teste.csv` e `reports/figuras/` "
        "(8 PNGs). O modelo nativo é salvo em `models/modelo.cbm` com "
        "`models/model_card.json` por `filmes treinar`.\n"
    )

    # ---------------------------------------------- Conclusão
    adicionar("## 9. Conclusão\n")
    adicionar(
        f"O CatBoostClassifier multirrótulo com as 10 features atinge F1 macro "
        f"{_fixo(resultado.f1_macro)}, F1 micro {_fixo(resultado.f1_micro)}, subset "
        f"accuracy {_pct(resultado.subset_accuracy)} e hamming loss "
        f"{_fixo(resultado.hamming_loss)} no teste, contra F1 macro zero do baseline "
        f"ingênuo e {_fixo(metricas_regra['f1_macro'])} de F1 macro da regra de limiar "
        "simples. O resultado é excelente para o desafio e, ao mesmo tempo, humilde: o "
        "dataset tem regras determinísticas com ruído, e o modelo aprende basicamente três "
        "cortes (violência, humor, cena romântica + diálogo). As outras seis features não "
        "agregam sinal mensurável. Para um portfólio, o projeto demonstra o ciclo completo "
        "de classificação multirrótulo com CatBoost, validação, métricas adequadas e "
        "análise crítica do teto de desempenho; para produção em cinema real, ainda são "
        "necessários dados não sintéticos, validação externa, calibração e auditoria.\n"
    )

    if figuras_salvas:
        adicionar("## Figuras\n")
        for chave, caminho in figuras_salvas.items():
            relativo = _caminho_relativo(caminho, destino.parent)
            adicionar(f"### {chave}\n")
            adicionar(f"![{chave}]({relativo})\n")
    elif not figuras:
        adicionar("## Figuras\n")
        adicionar("Figuras não geradas nesta execução (`figuras=False`).\n")

    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text("\n".join(partes), encoding="utf-8")
    if extras:
        pass
    return destino
