import pytest

from filmes.dados import ALVOS, CATEGORICAS, PREDITORAS, ErroDeDados
from filmes.features import matriz, montar_linha


@pytest.fixture
def linha_valida() -> dict[str, object]:
    return {
        "duration_minutes": 130,
        "cast_count": 12,
        "has_superstars": 1,
        "explosions_count": 2,
        "music_style": "orchestral",
        "director_fame": "high",
        "dialogue_density": 4.0,
        "has_romantic_scene": 1,
        "humor_level": 8.5,
        "violence_level": 8.5,
    }


class TestMatriz:
    def test_x_e_y(self, base):
        X, y = matriz(base)
        assert list(X.columns) == PREDITORAS
        assert list(y.columns) == ALVOS
        assert len(X) == len(y) == 2_000
        assert all(alvo not in X.columns for alvo in ALVOS)

    def test_copia_sem_mutar_original(self, base):
        X, y = matriz(base)
        X.iloc[0, 0] = -999
        y.iloc[0, 0] = 99
        assert base.iloc[0]["duration_minutes"] > 0
        assert base.iloc[0]["is_action"] in (0, 1)

    def test_categoricas_no_lugar(self, base):
        X, _ = matriz(base)
        for coluna in CATEGORICAS:
            assert coluna in X.columns


class TestMontarLinha:
    def test_linha_valida(self, linha_valida):
        linha = montar_linha(linha_valida)
        assert linha.shape == (1, 10)
        assert list(linha.columns) == PREDITORAS
        assert linha.loc[0, "duration_minutes"] == 130
        assert linha.loc[0, "music_style"] == "orchestral"

    def test_variavel_ausente(self, linha_valida):
        del linha_valida["music_style"]
        with pytest.raises(ValueError, match="Variáveis ausentes"):
            montar_linha(linha_valida)

    def test_categoria_invalida(self, linha_valida):
        linha_valida["director_fame"] = "desconhecido"
        with pytest.raises(ErroDeDados, match="categorias desconhecidas"):
            montar_linha(linha_valida)

    def test_valor_fora_da_faixa(self, linha_valida):
        linha_valida["violence_level"] = 11
        with pytest.raises(ErroDeDados, match="entre 0 e 10"):
            montar_linha(linha_valida)

    def test_inteiro_fracionario(self, linha_valida):
        linha_valida["duration_minutes"] = 120.5
        with pytest.raises(ValueError, match="inteiros"):
            montar_linha(linha_valida)

    def test_valor_nao_numerico(self, linha_valida):
        linha_valida["humor_level"] = "muito"
        with pytest.raises(ErroDeDados, match="nulos"):
            montar_linha(linha_valida)
