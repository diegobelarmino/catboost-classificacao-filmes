import pytest
from conftest import CSV

from filmes.cli import main
from filmes.modelo import treinar_final
from filmes.persistencia import salvar_modelo


def _argumentos_prever(pasta_modelo: str) -> list[str]:
    return [
        "prever",
        "--duracao",
        "130",
        "--elenco",
        "12",
        "--superestrelas",
        "1",
        "--explosoes",
        "2",
        "--trilha",
        "orchestral",
        "--fama-diretor",
        "high",
        "--densidade-dialogo",
        "4.0",
        "--cena-romantica",
        "1",
        "--humor",
        "8.5",
        "--violencia",
        "8.5",
        "--modelo",
        pasta_modelo,
    ]


def test_resumo(capsys):
    codigo = main(["resumo", "--dados", str(CSV)])
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "2.000" in saida
    assert "10 preditoras" in saida
    assert "Ação" in saida
    assert "regras de fronteira" in saida


def test_resumo_arquivo_inexistente(tmp_path, capsys):
    codigo = main(["resumo", "--dados", str(tmp_path / "nada.csv")])
    erro = capsys.readouterr().err
    assert codigo == 2
    assert "erro:" in erro


def test_comando_invalido(capsys):
    codigo = main(["voar"])
    assert codigo == 2


def test_help(capsys):
    codigo = main(["--help"])
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "gêneros de filmes" in saida


def test_prever_sem_modelo(tmp_path, capsys):
    codigo = main(_argumentos_prever(str(tmp_path / "modelo_ausente")))
    erro = capsys.readouterr().err
    assert codigo == 2
    assert "ausente" in erro


def test_prever_com_modelo_salvo(tmp_path, base_pequena, capsys):
    modelo, resultado = treinar_final(
        base_pequena,
        depth=2,
        learning_rate=0.1,
        iterations=4,
        fracao_teste=0.25,
        thread_count=1,
    )
    salvar_modelo(modelo, resultado, tmp_path)
    codigo = main(_argumentos_prever(str(tmp_path)))
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "limiar:" in saida
    assert "Ação" in saida
    assert "Comédia" in saida
    assert "Romance" in saida
    assert "prob=" in saida
    assert "-> SIM" in saida or "-> nao" in saida


def test_prever_categoria_invalida(tmp_path):
    argumentos = _argumentos_prever(str(tmp_path))
    argumentos[argumentos.index("--trilha") + 1] = "sertanejo"
    assert main(argumentos) == 2


def test_relatorio_com_sem_figuras_customizado(tmp_path, base_pequena, capsys):
    dados = tmp_path / "dados.csv"
    base_pequena.to_csv(dados, index=False)
    codigo = main(
        [
            "relatorio",
            "--dados",
            str(dados),
            "--saida",
            str(tmp_path / "relatorio.md"),
            "--sem-figuras",
            "--folds",
            "2",
            "--iteracoes",
            "2",
            "--repeticoes",
            "1",
            "--threads",
            "1",
        ]
    )
    saida = capsys.readouterr().out
    assert codigo == 0
    assert "relatorio:" in saida
    assert (tmp_path / "relatorio.md").exists()
    assert not (tmp_path / "figuras").exists()


@pytest.mark.parametrize("comando", ["resumo", "relatorio", "treinar", "prever"])
def test_comandos_registrados(comando, capsys):
    codigo = main([comando, "--help"])
    assert codigo == 0
    assert "usage:" in capsys.readouterr().out
