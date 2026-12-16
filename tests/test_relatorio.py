import json

import pytest
from conftest import CSV

from filmes.relatorio import gerar_relatorio

GRADE_MINIMA = {"depth": [2], "learning_rate": [0.1]}


@pytest.fixture(scope="session")
def relatorio(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("relatorio")
    destino = gerar_relatorio(
        pasta / "relatorio.md",
        pasta / "figuras",
        dados=CSV,
        grade=GRADE_MINIMA,
        folds=2,
        iteracoes=3,
        n_repeats=1,
        thread_count=1,
    )
    return destino, destino.read_text(encoding="utf-8")


def test_relatorio_tem_as_secoes(relatorio):
    _, texto = relatorio
    for secao in (
        "Resumo executivo",
        "1. Dados e qualidade",
        "2. Análise exploratória",
        "3. Preparação e metodologia",
        "4. Seleção do modelo",
        "5. Avaliação final no conjunto de teste",
        "6. Interpretação do modelo",
        "7. Limitações e recomendações",
        "8. Reprodutibilidade",
        "9. Conclusão",
    ):
        assert secao.lower() in texto.lower()


def test_relatorio_usa_a_base_e_as_features(relatorio):
    _, texto = relatorio
    assert "2.000 filmes" in texto
    assert "10 preditoras" in texto
    assert "multirrótulo" in texto
    assert "music_style" in texto
    assert "director_fame" in texto


def test_relatorio_destaca_regras_e_baselines(relatorio):
    _, texto = relatorio
    assert "violence_level" in texto
    assert "humor_level" in texto
    assert "has_romantic_scene" in texto
    assert "Baseline: regras" in texto or "baseline de regras" in texto
    assert "F1 macro" in texto
    assert "subset accuracy" in texto


def test_relatorio_gera_oito_figuras(relatorio):
    destino, _ = relatorio
    pasta = destino.parent / "figuras"
    pngs = {p.name for p in pasta.glob("*.png")}
    assert pngs == {
        "01_balanceamento.png",
        "02_combinacoes_rotulos.png",
        "03_distribuicoes_por_rotulo.png",
        "04_correlacao_alvo.png",
        "05_curvas_roc_pr.png",
        "06_matrizes_confusao.png",
        "07_metricas_por_limiar.png",
        "08_importancias.png",
    }
    for nome in pngs:
        assert (pasta / nome).stat().st_size > 0


def test_relatorio_gera_extras(relatorio):
    destino, _ = relatorio
    pasta = destino.parent
    for nome in (
        "busca_hiperparametros.csv",
        "metricas_por_rotulo.csv",
        "importancias_catboost.csv",
        "importancias_permutacao.csv",
        "limiares.csv",
        "predicoes_teste.csv",
        "metricas.json",
    ):
        assert (pasta / nome).exists(), nome

    dados = json.loads((pasta / "metricas.json").read_text(encoding="utf-8"))
    assert dados["dados"]["resumo"]["registros"] == 2_000
    assert dados["modelo"]["busca_cv"]["candidatos_avaliados"] == 1
    assert len(dados["modelo"]["resultado"]) > 10
    assert len(dados["avaliacao_teste"]["metricas_por_rotulo"]) == 3
    assert dados["avaliacao_teste"]["baseline_regras"]["metricas"]["f1_macro"] > 0.5
    assert len(dados["importancias"]["permutacao"]) == 10

    import pandas as pd

    predicoes = pd.read_csv(pasta / "predicoes_teste.csv")
    assert len(predicoes) == 400
    assert {"is_action_real", "is_action_previsto", "is_action_probabilidade"} <= set(
        predicoes.columns
    )


def test_relatorio_sem_figuras(tmp_path, base_pequena):
    dados = tmp_path / "dados.csv"
    base_pequena.to_csv(dados, index=False)
    destino = gerar_relatorio(
        tmp_path / "relatorio.md",
        None,
        dados=dados,
        grade=GRADE_MINIMA,
        folds=2,
        iteracoes=2,
        n_repeats=1,
        figuras=False,
        salvar_extras=False,
        thread_count=1,
    )
    assert destino.exists()
    assert "Figuras não geradas" in destino.read_text(encoding="utf-8")
    assert not (tmp_path / "figuras").exists()
