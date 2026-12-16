import numpy as np
import pytest

from filmes.avaliacao import (
    baseline_zeros,
    matrizes_confusao,
    melhor_limiar_por_macro_f1,
    metricas_multilabel,
    metricas_por_rotulo,
    metricas_rotulo,
    prever_rotulos,
    tabela_limiares,
)
from filmes.dados import ALVOS, matriz_alvos


class TestMetricasRotulo:
    def test_perfeito(self):
        resultado = metricas_rotulo([0, 0, 1, 1], [0.05, 0.2, 0.8, 0.95])
        assert resultado["tp"] == 2
        assert resultado["tn"] == 2
        assert resultado["fp"] == 0
        assert resultado["fn"] == 0
        assert resultado["precisao"] == 1.0
        assert resultado["revocacao"] == 1.0
        assert resultado["f1"] == 1.0
        assert resultado["especificidade"] == 1.0
        assert resultado["roc_auc"] == 1.0
        assert resultado["pr_auc"] == 1.0

    def test_tudo_zero(self):
        resultado = metricas_rotulo([0, 1, 0, 1], [0.0, 0.1, 0.2, 0.3], 0.9)
        assert resultado["tp"] == 0
        assert resultado["revocacao"] == 0.0
        assert resultado["precisao"] == 0.0
        assert resultado["f1"] == 0.0
        assert resultado["especificidade"] == 1.0
        assert resultado["acuracia"] == 0.5

    def test_classe_unica_auc_nan(self):
        resultado = metricas_rotulo([0, 0, 0], [0.1, 0.2, 0.3])
        assert np.isnan(resultado["roc_auc"])
        assert np.isnan(resultado["pr_auc"])

    def test_limiar_invalido(self):
        with pytest.raises(ValueError, match="entre 0 e 1"):
            metricas_rotulo([0, 1], [0.2, 0.8], 1.2)

    def test_probabilidade_invalida(self):
        with pytest.raises(ValueError, match="entre 0 e 1"):
            metricas_rotulo([0, 1], [0.2, 1.2])

    def test_rotulo_invalido(self):
        with pytest.raises(ValueError, match="0 e 1"):
            metricas_rotulo([0, 2], [0.2, 0.8])


class TestMultilabel:
    def test_perfeito(self):
        y = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 0], [1, 1, 1]])
        prob = np.array([[0.9, 0.1, 0.2], [0.1, 0.8, 0.7], [0.1, 0.2, 0.1], [0.8, 0.9, 0.9]])
        resultado = metricas_multilabel(y, prob)
        assert resultado["subset_accuracy"] == 1.0
        assert resultado["hamming_loss"] == 0.0
        assert resultado["f1_macro"] == 1.0
        assert resultado["f1_micro"] == 1.0
        assert resultado["precisao_macro"] == 1.0
        assert resultado["revocacao_macro"] == 1.0
        assert resultado["roc_auc_macro"] == 1.0
        assert resultado["pr_auc_macro"] == 1.0
        assert resultado["cardinalidade_real"] == pytest.approx(6 / 4)
        assert resultado["cardinalidade_prevista"] == pytest.approx(6 / 4)
        assert resultado["taxa_sem_rotulo_real"] == pytest.approx(0.25)

    def test_erros_conhecidos(self):
        y = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
        prob = np.array([[0.9, 0.1, 0.1], [0.8, 0.1, 0.1], [0.1, 0.1, 0.9], [0.1, 0.1, 0.1]])
        resultado = metricas_multilabel(y, prob)
        assert resultado["subset_accuracy"] == pytest.approx(0.75)
        assert resultado["hamming_loss"] == pytest.approx(2 / 12)
        assert resultado["f1_macro"] == pytest.approx(5 / 9)

    def test_formato_invalido(self):
        with pytest.raises(ValueError, match="matrizes"):
            metricas_multilabel(np.array([[1, 0]]), np.array([0.9, 0.1]))
        with pytest.raises(ValueError, match="mesmo tamanho"):
            metricas_multilabel(np.array([[1, 0]]), np.array([[0.9, 0.1], [0.2, 0.3]]))

    def test_base_zeros_baseline(self, base):
        y = matriz_alvos(base)
        piso = baseline_zeros(y)
        assert piso["subset_accuracy"] == pytest.approx(844 / 2_000)
        assert piso["hamming_loss"] == pytest.approx(1_492 / 6_000)
        assert piso["f1_macro"] == 0.0
        assert piso["f1_micro"] == 0.0
        assert piso["cardinalidade_prevista"] == 0.0
        assert piso["taxa_sem_rotulo_prevista"] == 1.0

    def test_metricas_por_rotulo(self, base):
        y = matriz_alvos(base)
        prob = np.zeros_like(y, dtype=float)
        prob[:, 0] = 1.0
        tabela = metricas_por_rotulo(y, prob, 0.5, ALVOS)
        assert tabela["alvo"].tolist() == ALVOS
        assert len(tabela) == 3
        assert tabela.loc[0, "suporte"] == 558
        assert tabela.loc[0, "tp"] == 558
        assert tabela.loc[0, "fp"] == 1_442
        assert tabela.loc[1, "tp"] == 0
        assert tabela.loc[1, "suporte"] == 534

    def test_tamanho_de_alvos_incompativel(self, base):
        y = matriz_alvos(base)
        with pytest.raises(ValueError, match="uma entrada por coluna"):
            metricas_por_rotulo(y, np.zeros_like(y, dtype=float), 0.5, ["a"])

    def test_matrizes_confusao(self):
        y = np.array([[0, 0, 1], [1, 1, 1], [0, 1, 0], [1, 0, 0]])
        prob = np.array([[0.1, 0.2, 0.9], [0.8, 0.1, 0.7], [0.2, 0.9, 0.1], [0.9, 0.2, 0.2]])
        matrizes = matrizes_confusao(y, prob, 0.5)
        assert matrizes.shape == (3, 2, 2)
        assert matrizes[0].tolist() == [[2, 0], [0, 2]]
        assert matrizes[1].tolist() == [[2, 0], [1, 1]]
        assert matrizes[2].tolist() == [[2, 0], [0, 2]]
        assert matrizes.sum() == 12

    def test_prever_rotulos(self):
        prob = np.array([[0.9, 0.4, 0.5], [0.1, 0.8, 0.2]])
        assert prever_rotulos(prob, 0.5).tolist() == [[1, 0, 1], [0, 1, 0]]
        with pytest.raises(ValueError, match="entre 0 e 1"):
            prever_rotulos(prob, 2)


class TestLimiares:
    def test_tabela_padrao(self, base):
        y = matriz_alvos(base)
        prob = np.full(y.shape, 0.5, dtype=float)
        tabela = tabela_limiares(y, prob)
        assert len(tabela) == 19
        assert {
            "limiar",
            "subset_accuracy",
            "hamming_loss",
            "micro_f1",
            "macro_f1",
            "f1_rotulo_0",
            "f1_rotulo_1",
            "f1_rotulo_2",
        } <= set(tabela.columns)
        assert tabela["macro_f1"].between(0, 1).all()

    def test_limiares_customizados(self):
        y = np.array([[0, 1, 0], [1, 0, 1]])
        prob = np.array([[0.2, 0.8, 0.3], [0.7, 0.1, 0.9]])
        tabela = tabela_limiares(y, prob, limiares=[0.1, 0.5, 0.95])
        assert tabela["limiar"].tolist() == [0.1, 0.5, 0.95]
        assert tabela.loc[1, "macro_f1"] == pytest.approx(1.0)
        assert tabela.loc[0, "macro_f1"] == pytest.approx(2 / 3)
        assert tabela.loc[2, "macro_f1"] == 0.0

    def test_melhor_limiar_por_macro_f1(self, base):
        y = matriz_alvos(base)
        prob = np.full(y.shape, 0.5, dtype=float)
        melhor = melhor_limiar_por_macro_f1(y, prob)
        assert 0.05 <= melhor["limiar"] <= 0.95
        assert 0 <= melhor["macro_f1"] <= 1
        assert 0 <= melhor["hamming_loss"] <= 1
        assert "subset_accuracy" in melhor
