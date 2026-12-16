import pandas as pd
import pytest

from filmes.dados import ALVOS, NUMERICAS
from filmes.perfil import (
    balanceamento,
    cardinalidade,
    combinacoes,
    correlacoes,
    medias_por_rotulo,
    regras_de_fronteira,
    taxa_por_categoria,
    taxas_categoricas,
)


class TestRotulos:
    def test_balanceamento(self, base):
        tabela = balanceamento(base)
        assert tabela["rotulo"].tolist() == ALVOS
        assert tabela["nome"].tolist() == ["Ação", "Comédia", "Romance"]
        assert tabela["suporte"].tolist() == [558, 534, 400]
        assert tabela["proporcao"].tolist() == pytest.approx([558 / 2000, 534 / 2000, 0.2])

    def test_cardinalidade(self, base):
        tabela = cardinalidade(base)
        assert tabela["rotulos_por_filme"].tolist() == [0, 1, 2, 3]
        assert tabela["registros"].tolist() == [844, 844, 288, 24]
        assert tabela["proporcao"].sum() == pytest.approx(1.0)

    def test_combinacoes(self, base):
        tabela = combinacoes(base)
        assert len(tabela) == 8
        assert tabela["registros"].sum() == 2_000
        assert tabela.iloc[0]["combinacao"] == "nenhum"
        assert tabela.iloc[0]["registros"] == 844
        assert set(tabela["combinacao"]) == {
            "nenhum",
            "action",
            "comedy",
            "romance",
            "action+comedy",
            "action+romance",
            "comedy+romance",
            "action+comedy+romance",
        }


class TestSinais:
    def test_correlacoes_formato(self, base):
        tabela = correlacoes(base)
        assert list(tabela.index) == NUMERICAS
        assert list(tabela.columns) == ALVOS
        assert tabela.loc["violence_level", "is_action"] == pytest.approx(0.748, abs=0.005)
        assert tabela.loc["humor_level", "is_comedy"] == pytest.approx(0.736, abs=0.005)
        assert tabela.loc["has_romantic_scene", "is_romance"] == pytest.approx(0.509, abs=0.005)
        assert tabela.loc["explosions_count", "is_action"] == pytest.approx(0.0, abs=0.03)
        assert tabela.loc["cast_count", "is_romance"] == pytest.approx(0.0, abs=0.06)

    def test_medias_por_rotulo(self, base):
        medias = medias_por_rotulo(base)
        assert set(medias) == set(ALVOS)
        for tabela in medias.values():
            assert list(tabela.columns) == [0, 1]
            assert set(tabela.index) == set(NUMERICAS)
        assert medias["is_action"].loc["violence_level", 1] > 8
        assert medias["is_comedy"].loc["humor_level", 1] > 8
        assert medias["is_romance"].loc["dialogue_density", 1] > 3.5

    def test_taxa_por_categoria(self, base):
        tabela = taxa_por_categoria(base, "music_style")
        assert len(tabela) == 5
        assert tabela["registros"].sum() == 2_000
        for alvo in ALVOS:
            assert tabela[alvo].between(0, 1).all()
        outra = taxa_por_categoria(base, "director_fame")
        assert len(outra) == 3
        assert outra["registros"].sum() == 2_000

    def test_taxa_por_categoria_invalida(self, base):
        with pytest.raises(ValueError, match="desconhecida"):
            taxa_por_categoria(base, "duration_minutes")

    def test_taxas_categoricas(self, base):
        taxas = taxas_categoricas(base)
        assert set(taxas) == {"music_style", "director_fame"}

    def test_regras_de_fronteira(self, base):
        regras = regras_de_fronteira(base)
        assert set(regras) == set(ALVOS)
        assert regras["is_action"]["corte_minimo_positivo"] == pytest.approx(7.01)
        assert regras["is_action"]["positivos_abaixo_do_corte"] == 0
        assert regras["is_action"]["negativos_no_mesmo_lado"] == 61
        assert regras["is_comedy"]["corte_minimo_positivo"] == pytest.approx(7.01)
        assert regras["is_comedy"]["negativos_no_mesmo_lado"] == 67
        assert regras["is_romance"]["corte_minimo_positivo"] == pytest.approx(3.01)
        assert regras["is_romance"]["positivos_sem_cena_romantica"] == 0
        assert regras["is_romance"]["negativos_no_mesmo_lado"] == 83
        assert isinstance(regras["is_action"]["regra"], str)

    def test_regras_em_base_sem_positivos(self, base):
        copia = base.head(120).copy()
        copia["is_action"] = 0
        regras = regras_de_fronteira(copia)
        assert regras["is_action"]["regra"] == "sem positivos"
        assert isinstance(copia, pd.DataFrame)
