import numpy as np
import pytest
from catboost import CatBoostClassifier

from filmes.avaliacao import metricas_rotulo
from filmes.dados import ALVOS, PREDITORAS
from filmes.features import matriz
from filmes.modelo import (
    Busca,
    Resultado,
    baseline_regras,
    criar_modelo,
    dividir,
    grade_padrao,
    importancia_catboost,
    importancia_permutacao,
    probabilidades,
    treinar_final,
    validar_cruzado,
)

GRADE_MINIMA = {"depth": [2], "learning_rate": [0.1]}


@pytest.fixture(scope="module")
def ajustado(base_pequena):
    modelo, resultado = treinar_final(
        base_pequena,
        depth=2,
        learning_rate=0.1,
        iterations=5,
        fracao_teste=0.25,
        semente=42,
        thread_count=1,
    )
    _, teste = dividir(base_pequena, fracao_teste=0.25, semente=42)
    return modelo, resultado, teste


class TestDivisao:
    def test_estratificada_por_combinacao(self, base_pequena):
        treino, teste = dividir(base_pequena, fracao_teste=0.25)
        assert len(treino) + len(teste) == len(base_pequena)
        assert len(teste) == 100
        assert treino["is_action"].mean() == pytest.approx(
            base_pequena["is_action"].mean(), abs=0.05
        )

    def test_reprodutivel(self, base_pequena):
        a, _ = dividir(base_pequena, semente=7)
        b, _ = dividir(base_pequena, semente=7)
        assert a.index.tolist() == b.index.tolist()

    @pytest.mark.parametrize("fracao", [0, 1, -0.2, 2])
    def test_fracao_invalida(self, base_pequena, fracao):
        with pytest.raises(ValueError, match="entre 0 e 1"):
            dividir(base_pequena, fracao_teste=fracao)


class TestModelo:
    def test_grade_padrao(self):
        grade = grade_padrao()
        assert set(grade) == {"depth", "learning_rate"}
        total = 1
        for valores in grade.values():
            total *= len(valores)
        assert total == 4

    def test_criar_modelo(self):
        modelo = criar_modelo(
            depth=3,
            learning_rate=0.1,
            iterations=5,
            l2_leaf_reg=5,
            boosting_type="Plain",
            semente=7,
            thread_count=1,
        )
        assert isinstance(modelo, CatBoostClassifier)
        params = modelo.get_params()
        assert params["depth"] == 3
        assert params["iterations"] == 5
        assert params["learning_rate"] == pytest.approx(0.1)
        assert params["l2_leaf_reg"] == pytest.approx(5)
        assert params["loss_function"] == "MultiLogloss"
        assert params["random_seed"] == 7

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"iterations": 0},
            {"depth": 0},
            {"learning_rate": 0},
            {"learning_rate": 1.2},
            {"l2_leaf_reg": -1},
            {"boosting_type": "Turbo"},
            {"thread_count": 0},
        ],
    )
    def test_parametros_invalidos(self, kwargs):
        with pytest.raises(ValueError):
            criar_modelo(**kwargs)

    def test_validar_cruzado_pequena(self, base_pequena):
        busca = validar_cruzado(
            base_pequena,
            grade=GRADE_MINIMA,
            folds=2,
            iteracoes=3,
            thread_count=1,
        )
        assert isinstance(busca, Busca)
        assert len(busca.tabela) == 1
        assert busca.melhor_depth == 2
        assert busca.melhor_learning_rate == pytest.approx(0.1)
        assert busca.melhor_iteracoes == 3
        assert busca.melhor_l2_leaf_reg == pytest.approx(3.0)
        assert busca.melhor_boosting_type == "Plain"
        assert 0 <= busca.f1_macro_cv <= 1
        assert busca.desvio_f1_macro_cv >= 0
        assert {
            "posicao",
            "profundidade",
            "taxa_aprendizado",
            "iteracoes",
            "f1_macro_cv",
            "desvio_macro",
            "subset_accuracy_cv",
            "hamming_loss_cv",
            "tempo_medio_s",
        } <= set(busca.tabela.columns)
        assert set(busca.parametros) == {
            "depth",
            "learning_rate",
            "iterations",
            "l2_leaf_reg",
            "boosting_type",
        }

    def test_validar_cruzado_reprodutivel(self, base_pequena):
        a = validar_cruzado(
            base_pequena,
            grade=GRADE_MINIMA,
            folds=2,
            iteracoes=3,
            thread_count=1,
        )
        b = validar_cruzado(
            base_pequena,
            grade=GRADE_MINIMA,
            folds=2,
            iteracoes=3,
            thread_count=1,
        )
        assert a.f1_macro_cv == pytest.approx(b.f1_macro_cv)
        assert a.parametros == b.parametros

    def test_validar_cruzado_folds_invalidos(self, base_pequena):
        with pytest.raises(ValueError, match="pelo menos 2"):
            validar_cruzado(base_pequena, grade=GRADE_MINIMA, folds=1, iteracoes=2)


class TestTreinoFinal:
    def test_resultado_e_metricas(self, ajustado):
        modelo, resultado, teste = ajustado
        assert isinstance(modelo, CatBoostClassifier)
        assert isinstance(resultado, Resultado)
        assert resultado.depth == 2
        assert resultado.iterations == 5
        assert resultado.limiar == 0.5
        assert 0 <= resultado.subset_accuracy <= 1
        assert 0 <= resultado.hamming_loss <= 1
        assert 0 <= resultado.f1_micro <= 1
        assert 0 <= resultado.f1_macro <= 1
        assert 0 <= resultado.precisao_macro <= 1
        assert 0 <= resultado.revocacao_macro <= 1
        assert 0 <= resultado.roc_auc_macro <= 1
        assert 0 <= resultado.pr_auc_macro <= 1
        assert 0 <= resultado.cardinalidade_real <= 3
        assert 0 <= resultado.cardinalidade_prevista <= 3
        assert resultado.subset_accuracy > 0.3
        assert resultado.f1_micro > 0.3
        assert len(teste) == 100

    def test_probabilidades(self, ajustado):
        modelo, _, teste = ajustado
        X_teste, _ = matriz(teste)
        prob = probabilidades(modelo, X_teste)
        assert prob.shape == (100, 3)
        assert ((prob >= 0) & (prob <= 1)).all()
        assert prob.sum(axis=1).min() >= 0

    def test_importancia_nativa(self, ajustado):
        modelo, _, _ = ajustado
        importancia = importancia_catboost(modelo)
        assert len(importancia) == 10
        assert set(importancia.index) == set(PREDITORAS)
        assert importancia.sum() == pytest.approx(1.0)
        assert importancia.is_monotonic_decreasing

    def test_importancia_permutacao(self, ajustado):
        modelo, _, teste = ajustado
        X_teste, y_teste = matriz(teste)
        tabela = importancia_permutacao(modelo, X_teste, y_teste, n_repeats=1, semente=42)
        assert list(tabela.columns) == ["macro_f1", "desvio", *ALVOS]
        assert set(tabela.index) == set(PREDITORAS)
        assert tabela["desvio"].ge(0).all()
        assert tabela["macro_f1"].is_monotonic_decreasing
        assert np.isfinite(tabela.to_numpy(dtype=float)).all()

    def test_importancia_permutacao_repeats_invalido(self, ajustado):
        modelo, _, teste = ajustado
        X_teste, y_teste = matriz(teste)
        with pytest.raises(ValueError, match="n_repeats"):
            importancia_permutacao(modelo, X_teste, y_teste, n_repeats=0)


class TestBaselineRegras:
    def test_regras_aprendidas_no_treino(self, base):
        treino, teste = dividir(base)
        baseline = baseline_regras(treino, teste)
        assert 6.5 < baseline["violencia_min"] <= 7.2
        assert 6.5 < baseline["humor_min"] <= 7.2
        assert 2.5 < baseline["dialogo_min"] <= 3.2
        previsoes = baseline["previsoes"]
        assert previsoes.shape == (len(teste), 3)
        assert set(np.unique(previsoes.to_numpy())) <= {0, 1}
        metricas = baseline["metricas"]
        assert metricas["subset_accuracy"] > 0.8
        assert metricas["f1_macro"] > 0.8
        assert metricas["hamming_loss"] < 0.08

    def test_teto_da_regra_em_teste_pequeno(self, base_pequena):
        treino, teste = dividir(base_pequena, fracao_teste=0.25)
        baseline = baseline_regras(treino, teste)
        assert baseline["previsoes"].shape == (len(teste), 3)
        assert 0 <= baseline["metricas"]["subset_accuracy"] <= 1

    def test_regra_sem_positivos_no_treino(self, base):
        treino, teste = dividir(base)
        treino_sem = treino.copy()
        treino_sem["is_action"] = 0
        baseline = baseline_regras(treino_sem, teste)
        assert baseline["violencia_min"] == float("inf")
        assert baseline["previsoes"]["is_action"].sum() == 0

    def test_percentual_de_rotulos_perfeitos(self, base):
        treino, teste = dividir(base)
        baseline = baseline_regras(treino, teste)
        acuracia_acao = metricas_rotulo(
            teste["is_action"], baseline["previsoes"]["is_action"].astype(float)
        )["acuracia"]
        assert acuracia_acao > 0.9
