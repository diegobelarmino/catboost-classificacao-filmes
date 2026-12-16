"""CatBoostClassifier multirrótulo: divisão, validação cruzada, treino e interpretação."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split

from .avaliacao import metricas_multilabel, metricas_rotulo
from .dados import ALVOS, CATEGORICAS, PREDITORAS, combinacao_rotulos
from .features import matriz

SEMENTE = 42
FRACAO_TESTE = 0.2
FOLDS = 3
ITERACOES = 300
L2_LEAF_REG = 3.0
BOOSTING_TYPE = "Plain"
THREAD_COUNT = 4
PROFUNDIDADES = (4, 6)
TAXAS_APRENDIZADO = (0.08, 0.12)
LIMIAR_PADRAO = 0.5

# Parâmetros iniciais; a busca em grade escolhe a combinação final.
PARAMETROS_PADRAO: dict[str, object] = {
    "depth": 4,
    "learning_rate": 0.08,
    "iterations": ITERACOES,
    "l2_leaf_reg": L2_LEAF_REG,
    "boosting_type": BOOSTING_TYPE,
}

COLUNAS_IMPORTANCIA = ["macro_f1", "desvio", *ALVOS]


@dataclass(frozen=True)
class Resultado:
    """Modelo escolhido e suas métricas no conjunto de teste."""

    depth: int
    learning_rate: float
    iterations: int
    l2_leaf_reg: float
    boosting_type: str
    limiar: float
    subset_accuracy: float
    hamming_loss: float
    f1_micro: float
    f1_macro: float
    precisao_micro: float
    revocacao_micro: float
    precisao_macro: float
    revocacao_macro: float
    roc_auc_macro: float
    pr_auc_macro: float
    cardinalidade_real: float
    cardinalidade_prevista: float
    taxa_sem_rotulo_real: float
    taxa_sem_rotulo_prevista: float


@dataclass(frozen=True)
class Busca:
    """Melhor combinação encontrada pela validação cruzada estratificada."""

    melhor_depth: int
    melhor_learning_rate: float
    melhor_iteracoes: int
    melhor_l2_leaf_reg: float
    melhor_boosting_type: str
    f1_macro_cv: float
    desvio_f1_macro_cv: float
    tabela: pd.DataFrame

    @property
    def parametros(self) -> dict[str, object]:
        return {
            "depth": self.melhor_depth,
            "learning_rate": self.melhor_learning_rate,
            "iterations": self.melhor_iteracoes,
            "l2_leaf_reg": self.melhor_l2_leaf_reg,
            "boosting_type": self.melhor_boosting_type,
        }


def grade_padrao() -> dict[str, list[object]]:
    """Grade da busca: 2 profundidades × 2 taxas de aprendizado = 4 combinações."""
    return {
        "depth": list(PROFUNDIDADES),
        "learning_rate": list(TAXAS_APRENDIZADO),
    }


def criar_modelo(
    depth: int = 4,
    learning_rate: float = 0.08,
    iterations: int = ITERACOES,
    l2_leaf_reg: float = L2_LEAF_REG,
    boosting_type: str = BOOSTING_TYPE,
    perda: str = "MultiLogloss",
    semente: int = SEMENTE,
    thread_count: int = THREAD_COUNT,
    cat_features: list[str] | None = None,
) -> CatBoostClassifier:
    """Cria o CatBoostClassifier multirrótulo sem escrever arquivos de log."""
    if iterations <= 0:
        raise ValueError("iterations precisa ser positivo.")
    if depth <= 0:
        raise ValueError("depth precisa ser positivo.")
    if not 0 < learning_rate <= 1:
        raise ValueError("learning_rate precisa estar entre 0 e 1.")
    if l2_leaf_reg < 0:
        raise ValueError("l2_leaf_reg não pode ser negativo.")
    if boosting_type not in {"Plain", "Ordered"}:
        raise ValueError("boosting_type precisa ser 'Plain' ou 'Ordered'.")
    if thread_count == 0 or thread_count < -1:
        raise ValueError("thread_count inválido.")
    return CatBoostClassifier(
        loss_function=perda,
        iterations=int(iterations),
        learning_rate=float(learning_rate),
        depth=int(depth),
        l2_leaf_reg=float(l2_leaf_reg),
        boosting_type=boosting_type,
        random_seed=int(semente),
        thread_count=int(thread_count),
        cat_features=list(CATEGORICAS if cat_features is None else cat_features),
        allow_writing_files=False,
        verbose=False,
    )


def probabilidades(modelo: CatBoostClassifier, X: pd.DataFrame) -> np.ndarray:
    """Probabilidades (n × 3) na ordem de ALVOS; normaliza 1D para 2D."""
    prob = np.asarray(modelo.predict_proba(X), dtype=float)
    if prob.ndim == 1:
        prob = prob.reshape(-1, 1)
    if prob.shape[1] != len(ALVOS):
        raise ValueError(
            f"O modelo devolveu {prob.shape[1]} colunas de probabilidade; esperado {len(ALVOS)}."
        )
    return prob


def dividir(
    base: pd.DataFrame,
    fracao_teste: float = FRACAO_TESTE,
    semente: int = SEMENTE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split estratificado pela combinação dos três gêneros (8 estratos)."""
    if not 0 < fracao_teste < 1:
        raise ValueError("A fração de teste precisa estar entre 0 e 1.")
    estratos = combinacao_rotulos(base)
    treino, teste = train_test_split(
        base,
        test_size=fracao_teste,
        random_state=semente,
        stratify=estratos,
    )
    return treino.sort_index(), teste.sort_index()


def validar_cruzado(
    base: pd.DataFrame,
    grade: dict[str, list[object]] | None = None,
    folds: int = FOLDS,
    iteracoes: int = ITERACOES,
    l2_leaf_reg: float = L2_LEAF_REG,
    boosting_type: str = BOOSTING_TYPE,
    semente: int = SEMENTE,
    thread_count: int = THREAD_COUNT,
) -> Busca:
    """Validação cruzada estratificada otimizando F1 macro dos três gêneros."""
    if folds < 2:
        raise ValueError("A validação cruzada precisa de pelo menos 2 folds.")
    grade_final = grade or grade_padrao()
    chaves = list(grade_final)
    combinacoes = list(product(*(grade_final[chave] for chave in chaves)))
    if not combinacoes:
        raise ValueError("A grade precisa de pelo menos uma combinação.")

    X, y = matriz(base)
    y_array = y.to_numpy(dtype=int)
    estratos = combinacao_rotulos(base)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=semente)

    linhas = []
    for parametros in combinacoes:
        config = dict(zip(chaves, parametros, strict=True))
        f1_macro: list[float] = []
        subset: list[float] = []
        hamming: list[float] = []
        inicio = perf_counter()
        for treino_idx, validacao_idx in cv.split(X, estratos):
            modelo = criar_modelo(
                depth=int(config.get("depth", PARAMETROS_PADRAO["depth"])),
                learning_rate=float(
                    config.get("learning_rate", PARAMETROS_PADRAO["learning_rate"])
                ),
                iterations=iteracoes,
                l2_leaf_reg=l2_leaf_reg,
                boosting_type=boosting_type,
                semente=semente,
                thread_count=thread_count,
            )
            modelo.fit(X.iloc[treino_idx], y.iloc[treino_idx])
            prob = probabilidades(modelo, X.iloc[validacao_idx])
            avaliacao = metricas_multilabel(y_array[validacao_idx], prob, LIMIAR_PADRAO)
            f1_macro.append(avaliacao["f1_macro"])
            subset.append(avaliacao["subset_accuracy"])
            hamming.append(avaliacao["hamming_loss"])
        tempo_medio = (perf_counter() - inicio) / folds
        linhas.append(
            {
                "profundidade": int(config.get("depth", PARAMETROS_PADRAO["depth"])),
                "taxa_aprendizado": float(
                    config.get("learning_rate", PARAMETROS_PADRAO["learning_rate"])
                ),
                "iteracoes": int(iteracoes),
                "f1_macro_cv": float(np.mean(f1_macro)),
                "desvio_macro": float(np.std(f1_macro)),
                "subset_accuracy_cv": float(np.mean(subset)),
                "hamming_loss_cv": float(np.mean(hamming)),
                "tempo_medio_s": float(tempo_medio),
            }
        )

    tabela = (
        pd.DataFrame(linhas)
        .sort_values(["f1_macro_cv", "subset_accuracy_cv"], ascending=False)
        .reset_index(drop=True)
    )
    tabela.insert(0, "posicao", np.arange(1, len(tabela) + 1))
    melhor = tabela.iloc[0]
    return Busca(
        melhor_depth=int(melhor["profundidade"]),
        melhor_learning_rate=float(melhor["taxa_aprendizado"]),
        melhor_iteracoes=int(iteracoes),
        melhor_l2_leaf_reg=float(l2_leaf_reg),
        melhor_boosting_type=boosting_type,
        f1_macro_cv=float(melhor["f1_macro_cv"]),
        desvio_f1_macro_cv=float(melhor["desvio_macro"]),
        tabela=tabela,
    )


def treinar_final(
    base: pd.DataFrame,
    depth: int = 4,
    learning_rate: float = 0.08,
    iterations: int = ITERACOES,
    l2_leaf_reg: float = L2_LEAF_REG,
    boosting_type: str = BOOSTING_TYPE,
    fracao_teste: float = FRACAO_TESTE,
    semente: int = SEMENTE,
    thread_count: int = THREAD_COUNT,
) -> tuple[CatBoostClassifier, Resultado]:
    """Treina no conjunto de treino e avalia uma única vez no holdout (limiar 0,5)."""
    treino, teste = dividir(base, fracao_teste=fracao_teste, semente=semente)
    X_treino, y_treino = matriz(treino)
    X_teste, y_teste = matriz(teste)

    modelo = criar_modelo(
        depth=depth,
        learning_rate=learning_rate,
        iterations=iterations,
        l2_leaf_reg=l2_leaf_reg,
        boosting_type=boosting_type,
        semente=semente,
        thread_count=thread_count,
    )
    modelo.fit(X_treino, y_treino)
    prob = probabilidades(modelo, X_teste)
    avaliacao = metricas_multilabel(y_teste.to_numpy(dtype=int), prob, LIMIAR_PADRAO)

    return modelo, Resultado(
        depth=int(depth),
        learning_rate=float(learning_rate),
        iterations=int(iterations),
        l2_leaf_reg=float(l2_leaf_reg),
        boosting_type=str(boosting_type),
        limiar=LIMIAR_PADRAO,
        subset_accuracy=avaliacao["subset_accuracy"],
        hamming_loss=avaliacao["hamming_loss"],
        f1_micro=avaliacao["f1_micro"],
        f1_macro=avaliacao["f1_macro"],
        precisao_micro=avaliacao["precisao_micro"],
        revocacao_micro=avaliacao["revocacao_micro"],
        precisao_macro=avaliacao["precisao_macro"],
        revocacao_macro=avaliacao["revocacao_macro"],
        roc_auc_macro=avaliacao["roc_auc_macro"],
        pr_auc_macro=avaliacao["pr_auc_macro"],
        cardinalidade_real=avaliacao["cardinalidade_real"],
        cardinalidade_prevista=avaliacao["cardinalidade_prevista"],
        taxa_sem_rotulo_real=avaliacao["taxa_sem_rotulo_real"],
        taxa_sem_rotulo_prevista=avaliacao["taxa_sem_rotulo_prevista"],
    )


def importancia_catboost(modelo: CatBoostClassifier) -> pd.Series:
    """Importância nativa do CatBoost normalizada para somar 1."""
    valores = np.asarray(modelo.get_feature_importance(), dtype=float)
    nomes = list(getattr(modelo, "feature_names_", PREDITORAS) or PREDITORAS)
    if len(nomes) != len(valores):
        nomes = list(PREDITORAS)
    total = valores.sum()
    if total > 0:
        valores = valores / total
    return pd.Series(valores, index=nomes, name="importancia").sort_values(ascending=False)


def importancia_permutacao(
    modelo: CatBoostClassifier,
    X_teste: pd.DataFrame,
    y_teste: pd.DataFrame | np.ndarray,
    n_repeats: int = 5,
    semente: int = SEMENTE,
) -> pd.DataFrame:
    """Queda de F1 ao permutar cada feature: macro e por gênero.

    Mede contribuição preditiva no teste com as features originais (sem
    one-hot), evitando o viés da importância nativa do CatBoost.
    """
    if n_repeats <= 0:
        raise ValueError("n_repeats precisa ser positivo.")
    y = np.asarray(y_teste, dtype=int)
    base_prob = probabilidades(modelo, X_teste)
    base_f1 = [
        metricas_rotulo(y[:, indice], base_prob[:, indice], LIMIAR_PADRAO)["f1"]
        for indice in range(len(ALVOS))
    ]
    base_macro = float(np.mean(base_f1))
    rng = np.random.default_rng(semente)

    linhas = []
    for coluna in X_teste.columns:
        quedas_macro: list[float] = []
        quedas_rotulos: list[list[float]] = [[] for _ in ALVOS]
        for _ in range(n_repeats):
            X_perm = X_teste.copy()
            X_perm[coluna] = rng.permutation(X_teste[coluna].to_numpy())
            prob = probabilidades(modelo, X_perm)
            f1s = [
                metricas_rotulo(y[:, indice], prob[:, indice], LIMIAR_PADRAO)["f1"]
                for indice in range(len(ALVOS))
            ]
            quedas_macro.append(base_macro - float(np.mean(f1s)))
            for indice, valor in enumerate(f1s):
                quedas_rotulos[indice].append(base_f1[indice] - valor)
        linha: dict[str, float | str] = {
            "variavel": coluna,
            "macro_f1": float(np.mean(quedas_macro)),
            "desvio": float(np.std(quedas_macro)),
        }
        for indice, alvo in enumerate(ALVOS):
            linha[alvo] = float(np.mean(quedas_rotulos[indice]))
        linhas.append(linha)

    return (
        pd.DataFrame(linhas)
        .set_index("variavel")
        .sort_values("macro_f1", ascending=False)
        .loc[:, COLUNAS_IMPORTANCIA]
    )


def baseline_regras(
    treino: pd.DataFrame,
    teste: pd.DataFrame,
) -> dict[str, object]:
    """Regra de limiar aprendida SÓ no treino e avaliada no teste.

    Serve de teto interpretável: os rótulos do dataset são quase determinísticos
    em `violence_level`, `humor_level` e `has_romantic_scene + dialogue_density`,
    com uma fração de ruído aleatório. Se o CatBoost não supera a regra, seu
    ganho é limitado pelo próprio gerador dos dados.
    """
    positivos_acao = treino.loc[treino["is_action"] == 1, "violence_level"]
    positivos_comedia = treino.loc[treino["is_comedy"] == 1, "humor_level"]
    positivos_romance = treino.loc[
        (treino["is_romance"] == 1) & (treino["has_romantic_scene"] == 1),
        "dialogue_density",
    ]
    violencia_min = float(positivos_acao.min()) if len(positivos_acao) else float("inf")
    humor_min = float(positivos_comedia.min()) if len(positivos_comedia) else float("inf")
    dialogo_min = float(positivos_romance.min()) if len(positivos_romance) else float("inf")

    previsoes = pd.DataFrame(0, index=teste.index, columns=ALVOS)
    previsoes["is_action"] = (teste["violence_level"] >= violencia_min).astype(int)
    previsoes["is_comedy"] = (teste["humor_level"] >= humor_min).astype(int)
    previsoes["is_romance"] = (
        (teste["has_romantic_scene"] == 1) & (teste["dialogue_density"] >= dialogo_min)
    ).astype(int)

    avaliacao = metricas_multilabel(
        teste[ALVOS].to_numpy(dtype=int),
        previsoes.to_numpy(dtype=float),
        LIMIAR_PADRAO,
    )
    return {
        "violencia_min": violencia_min,
        "humor_min": humor_min,
        "dialogo_min": dialogo_min,
        "previsoes": previsoes,
        "metricas": avaliacao,
    }
