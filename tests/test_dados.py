import pandas as pd
import pytest

from filmes.dados import (
    ALVOS,
    COLUNAS,
    PREDITORAS,
    ErroDeDados,
    carregar,
    combinacao_rotulos,
    resumo,
    resumo_faixas,
    validar,
)


class TestCarregar:
    def test_formato_do_desafio(self, base):
        assert list(base.columns) == COLUNAS
        assert len(PREDITORAS) == 10
        assert ALVOS == ["is_action", "is_comedy", "is_romance"]
        assert len(base) == 2_000
        assert len(base.columns) == 13

    def test_sem_nulos_nem_duplicatas(self, base):
        assert not base.isna().any().any()
        assert not base.duplicated().any()

    def test_tipos(self, base):
        for coluna in (
            "duration_minutes",
            "cast_count",
            "has_superstars",
            "explosions_count",
            "has_romantic_scene",
        ):
            assert base[coluna].dtype.kind == "i"
        for alvo in ALVOS:
            assert base[alvo].dtype.kind == "i"

    def test_resumo(self, base):
        info = resumo(base)
        assert info["registros"] == 2_000
        assert info["colunas"] == 13
        assert info["preditores"] == 10
        assert info["alvos"] == 3
        assert info["nulos"] == 0
        assert info["duplicados"] == 0
        assert info["filmes_sem_rotulo"] == 844
        assert info["filmes_multirrotulo"] == 312
        assert info["rotulos_por_filme"] == pytest.approx(1_492 / 2_000)
        assert info["taxa_action"] == pytest.approx(558 / 2_000)
        assert info["taxa_comedy"] == pytest.approx(534 / 2_000)
        assert info["taxa_romance"] == pytest.approx(400 / 2_000)

    def test_faixas(self, base):
        faixas = resumo_faixas(base)
        assert faixas["duration_minutes_min"] == 80
        assert faixas["duration_minutes_max"] == 180
        assert faixas["humor_level_min"] == 0
        assert faixas["humor_level_max"] == 10
        assert faixas["music_style_categorias"] == 5
        assert faixas["director_fame_categorias"] == 3

    def test_combinacao_de_rotulos(self, base):
        combinacao = combinacao_rotulos(base)
        contagem = combinacao.value_counts()
        assert contagem["nenhum"] == 844
        assert contagem["action"] == 323
        assert contagem["comedy"] == 304
        assert contagem["romance"] == 217
        assert contagem["action+comedy"] == 129
        assert contagem["action+romance"] == 82
        assert contagem["comedy+romance"] == 77
        assert contagem["action+comedy+romance"] == 24
        assert len(combinacao) == 2_000

    def test_arquivo_inexistente(self, tmp_path):
        with pytest.raises(ErroDeDados, match="não encontrado"):
            carregar(tmp_path / "nada.csv")

    def test_coluna_ausente(self, tmp_path):
        caminho = tmp_path / "incompleto.csv"
        pd.DataFrame({"duration_minutes": [120], "is_action": [1], "is_comedy": [0]}).to_csv(
            caminho, index=False
        )
        with pytest.raises(ErroDeDados, match="Colunas ausentes"):
            carregar(caminho)

    def test_csv_com_nulo(self, tmp_path, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], "humor_level"] = None
        caminho = tmp_path / "nulo.csv"
        copia.to_csv(caminho, index=False)
        with pytest.raises(ErroDeDados, match="nulos"):
            carregar(caminho)

    def test_inteiro_fracionario(self, tmp_path, base):
        copia = base.head(120).copy()
        copia["duration_minutes"] = copia["duration_minutes"].astype(float)
        copia.loc[copia.index[0], "duration_minutes"] = 120.5
        caminho = tmp_path / "fracionaria.csv"
        copia.to_csv(caminho, index=False)
        with pytest.raises(ErroDeDados, match="inteiros"):
            carregar(caminho)


class TestValidar:
    def test_base_valida(self, base_pequena):
        validar(base_pequena)

    def test_alvo_invalido(self, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], "is_action"] = 2
        with pytest.raises(ErroDeDados, match="0 ou 1"):
            validar(copia)

    def test_duracao_nao_positiva(self, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], "duration_minutes"] = 0
        with pytest.raises(ErroDeDados, match="positiva"):
            validar(copia)

    def test_elenco_nao_positivo(self, base):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], "cast_count"] = -1
        with pytest.raises(ErroDeDados, match="positivo"):
            validar(copia)

    @pytest.mark.parametrize(
        ("coluna", "valor", "mensagem"),
        [
            ("explosions_count", -1, "negativo"),
            ("dialogue_density", -0.5, "negativa"),
            ("humor_level", 10.5, "entre 0 e 10"),
            ("violence_level", -0.1, "entre 0 e 10"),
            ("has_superstars", 2, "0 ou 1"),
            ("has_romantic_scene", 2, "0 ou 1"),
        ],
    )
    def test_faixas_invalidas(self, base, coluna, valor, mensagem):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], coluna] = valor
        with pytest.raises(ErroDeDados, match=mensagem):
            validar(copia)

    @pytest.mark.parametrize("coluna", ["music_style", "director_fame"])
    def test_categoria_desconhecida(self, base, coluna):
        copia = base.head(120).copy()
        copia.loc[copia.index[0], coluna] = "desconhecido"
        with pytest.raises(ErroDeDados, match="categorias desconhecidas"):
            validar(copia)

    def test_base_pequena(self, base):
        with pytest.raises(ErroDeDados, match="pequena"):
            validar(base.head(50))

    def test_sem_alvos_para_predicao(self, base):
        linha = base[PREDITORAS].head(1).copy()
        validar(linha, exigir_alvos=False)

    def test_sem_alvos_ainda_valida_categoria(self, base):
        linha = base[PREDITORAS].head(1).copy()
        linha.loc[linha.index[0], "music_style"] = "sertanejo"
        with pytest.raises(ErroDeDados, match="categorias desconhecidas"):
            validar(linha, exigir_alvos=False)
