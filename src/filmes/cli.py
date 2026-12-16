"""Linha de comando do classificador multirrótulo de gêneros de filmes."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .avaliacao import prever_rotulos
from .dados import (
    ALVOS,
    ARQUIVO_PADRAO,
    CATEGORIAS_VALIDAS,
    NOMES_ROTULOS,
    carregar,
    resumo,
)
from .features import montar_linha
from .modelo import probabilidades, treinar_final, validar_cruzado
from .perfil import balanceamento, combinacoes, regras_de_fronteira
from .persistencia import PASTA_PADRAO, carregar_modelo, salvar_modelo
from .relatorio import CAMINHO_PADRAO, gerar_relatorio


def _milhar(valor: float) -> str:
    return f"{valor:,.0f}".replace(",", ".")


def _pct(valor: float) -> str:
    return f"{valor * 100:.2f}%".replace(".", ",")


def _comando_resumo(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    info = resumo(base)
    print(f"registros:        {_milhar(info['registros'])}")
    print(
        f"variaveis:        {info['preditores']} preditoras + {info['alvos']} alvos "
        "(acao, comedia, romance)"
    )
    print(f"nulos / duplicatas: {info['nulos']} / {info['duplicados']}")
    for _, linha in balanceamento(base).iterrows():
        print(f"{linha['nome']:<16} {_milhar(linha['suporte'])} ({_pct(linha['proporcao'])})")
    print(
        f"sem rotulo:       {_milhar(info['filmes_sem_rotulo'])} "
        f"({_pct(info['filmes_sem_rotulo'] / info['registros'])})"
    )
    print(f"rotulos por filme: {info['rotulos_por_filme']:.3f}")
    print("combinacoes:", combinacoes(base)["combinacao"].head(4).tolist())
    regras = regras_de_fronteira(base)
    print("regras de fronteira:")
    for alvo in ALVOS:
        print(f"  {alvo}: {regras[alvo].get('regra', 'n/d')}")
    return 0


def _comando_relatorio(args: argparse.Namespace) -> int:
    pasta_figuras = None if args.sem_figuras else args.figuras
    destino = gerar_relatorio(
        args.saida,
        pasta_figuras,
        dados=args.dados,
        folds=args.folds,
        iteracoes=args.iteracoes,
        n_repeats=args.repeticoes,
        figuras=not args.sem_figuras,
        thread_count=args.threads,
    )
    print(f"relatorio: {destino}")
    if pasta_figuras is not None:
        print(f"figuras:   {pasta_figuras}")
    return 0


def _comando_treinar(args: argparse.Namespace) -> int:
    base = carregar(args.dados)
    busca = validar_cruzado(
        base,
        folds=args.folds,
        iteracoes=args.iteracoes,
        semente=42,
        thread_count=args.threads,
    )
    modelo, resultado = treinar_final(
        base,
        depth=busca.melhor_depth,
        learning_rate=busca.melhor_learning_rate,
        iterations=busca.melhor_iteracoes,
        l2_leaf_reg=busca.melhor_l2_leaf_reg,
        boosting_type=busca.melhor_boosting_type,
        thread_count=args.threads,
    )
    caminho_modelo, caminho_card = salvar_modelo(modelo, resultado, args.saida)
    print(f"modelo salvo em: {caminho_modelo}")
    print(f"model card:      {caminho_card}")
    print(
        f"parametros:      depth={resultado.depth}, "
        f"learning_rate={resultado.learning_rate:.2f}, "
        f"iterations={resultado.iterations}, boosting={resultado.boosting_type}"
    )
    print(f"F1 macro CV:     {busca.f1_macro_cv:.4f} +/- {busca.desvio_f1_macro_cv:.4f}")
    print(f"F1 macro teste:  {resultado.f1_macro:.4f}")
    print(f"F1 micro teste:  {resultado.f1_micro:.4f}")
    print(f"subset accuracy: {resultado.subset_accuracy:.4f}")
    print(f"hamming loss:    {resultado.hamming_loss:.4f}")
    print(f"limiar:          {resultado.limiar:.2f}")
    return 0


def _comando_prever(args: argparse.Namespace) -> int:
    modelo, card = carregar_modelo(args.modelo)
    entrada = {
        "duration_minutes": args.duracao,
        "cast_count": args.elenco,
        "has_superstars": args.superestrelas,
        "explosions_count": args.explosoes,
        "music_style": args.trilha,
        "director_fame": args.fama_diretor,
        "dialogue_density": args.densidade_dialogo,
        "has_romantic_scene": args.cena_romantica,
        "humor_level": args.humor,
        "violence_level": args.violencia,
    }
    linha = montar_linha(entrada)
    probabilidade = probabilidades(modelo, linha)[0]
    limiar = float(args.limiar if args.limiar is not None else card.get("limiar", 0.5))
    previsto = prever_rotulos(probabilidade.reshape(1, -1), limiar)[0]
    print(f"limiar: {limiar:.2f}")
    for indice, alvo in enumerate(ALVOS):
        decisao = "SIM" if previsto[indice] else "nao"
        print(f"{NOMES_ROTULOS[alvo]:<8} prob={probabilidade[indice]:.3f} -> {decisao}")
    return 0


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="filmes",
        description="Classificação multirrótulo de gêneros de filmes com CatBoost.",
    )
    sub = parser.add_subparsers(dest="comando", required=True)

    resumo_cmd = sub.add_parser("resumo", help="Números principais da base no terminal.")
    resumo_cmd.add_argument("--dados", default=ARQUIVO_PADRAO)
    resumo_cmd.set_defaults(func=_comando_resumo)

    relatorio_cmd = sub.add_parser(
        "relatorio", help="Gera reports/relatorio.md, figuras e artefatos."
    )
    relatorio_cmd.add_argument("--dados", default=CAMINHO_PADRAO)
    relatorio_cmd.add_argument("--saida", default="reports/relatorio.md")
    relatorio_cmd.add_argument("--figuras", default="reports/figuras")
    relatorio_cmd.add_argument("--sem-figuras", action="store_true")
    relatorio_cmd.add_argument("--folds", type=int, default=3)
    relatorio_cmd.add_argument("--iteracoes", type=int, default=300)
    relatorio_cmd.add_argument("--repeticoes", type=int, default=5)
    relatorio_cmd.add_argument("--threads", type=int, default=4)
    relatorio_cmd.set_defaults(func=_comando_relatorio)

    treinar_cmd = sub.add_parser("treinar", help="Treina, avalia e salva o modelo.")
    treinar_cmd.add_argument("--dados", default=ARQUIVO_PADRAO)
    treinar_cmd.add_argument("--saida", default=PASTA_PADRAO)
    treinar_cmd.add_argument("--folds", type=int, default=3)
    treinar_cmd.add_argument("--iteracoes", type=int, default=300)
    treinar_cmd.add_argument("--threads", type=int, default=4)
    treinar_cmd.set_defaults(func=_comando_treinar)

    prever_cmd = sub.add_parser("prever", help="Classifica um filme nos três gêneros.")
    prever_cmd.add_argument("--duracao", type=int, required=True, help="minutos")
    prever_cmd.add_argument("--elenco", type=int, required=True, help="número de membros")
    prever_cmd.add_argument("--superestrelas", type=int, choices=[0, 1], required=True)
    prever_cmd.add_argument("--explosoes", type=int, required=True)
    prever_cmd.add_argument(
        "--trilha",
        choices=sorted(CATEGORIAS_VALIDAS["music_style"]),
        required=True,
    )
    prever_cmd.add_argument(
        "--fama-diretor",
        choices=sorted(CATEGORIAS_VALIDAS["director_fame"]),
        required=True,
    )
    prever_cmd.add_argument("--densidade-dialogo", type=float, required=True)
    prever_cmd.add_argument("--cena-romantica", type=int, choices=[0, 1], required=True)
    prever_cmd.add_argument("--humor", type=float, required=True)
    prever_cmd.add_argument("--violencia", type=float, required=True)
    prever_cmd.add_argument("--modelo", default=PASTA_PADRAO)
    prever_cmd.add_argument("--limiar", type=float, default=None)
    prever_cmd.set_defaults(func=_comando_prever)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as saida:
        return int(saida.code or 0)

    try:
        return int(args.func(args))
    except (ValueError, OSError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
