import json

import numpy as np
import pytest
from catboost import CatBoostClassifier

from filmes.dados import ALVOS, PREDITORAS
from filmes.modelo import probabilidades, treinar_final
from filmes.persistencia import carregar_modelo, salvar_modelo


@pytest.fixture(scope="module")
def modelo_treinado(base_pequena):
    return treinar_final(
        base_pequena,
        depth=2,
        learning_rate=0.1,
        iterations=4,
        fracao_teste=0.25,
        thread_count=1,
    )


def test_salvar_e_carregar(tmp_path, modelo_treinado, base_pequena):
    modelo, resultado = modelo_treinado
    caminho_modelo, caminho_card = salvar_modelo(modelo, resultado, tmp_path)

    assert caminho_modelo.exists()
    assert caminho_modelo.stat().st_size > 0
    assert caminho_card.exists()

    card = json.loads(caminho_card.read_text(encoding="utf-8"))
    assert card["algoritmo"] == "CatBoostClassifier"
    assert card["loss_function"] == "MultiLogloss"
    assert card["alvos"] == ALVOS
    assert len(card["preditores"]) == 10
    assert card["parametros"]["iterations"] == 4
    assert card["limiar"] == 0.5
    assert card["metricas_teste"]["f1_macro"] == pytest.approx(resultado.f1_macro)

    carregado, card_carregado = carregar_modelo(tmp_path)
    assert isinstance(carregado, CatBoostClassifier)
    assert card_carregado == card

    X = base_pequena[PREDITORAS].head(12)
    np.testing.assert_allclose(
        probabilidades(carregado, X),
        probabilidades(modelo, X),
        rtol=1e-6,
        atol=1e-6,
    )


def test_carregar_ausente(tmp_path):
    with pytest.raises(FileNotFoundError, match="ausente"):
        carregar_modelo(tmp_path / "nao_existe")

    (tmp_path / "modelo.cbm").write_bytes(b"nada")
    with pytest.raises(FileNotFoundError, match="ausente"):
        carregar_modelo(tmp_path)
