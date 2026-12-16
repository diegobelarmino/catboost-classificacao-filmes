# Changelog

Todas as mudanças relevantes deste projeto são registradas aqui.
O formato segue [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o
projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [0.1.0] - 2026-12-16

### Adicionado

- Leitura e validação do dataset `movies.csv` (2.000 filmes, 10 preditoras, 3
  alvos multirrótulo): checagem de nulos, duplicatas, tipos, faixas e
  categorias; combinações de rótulos e resumo de qualidade.
- Análise exploratória com suporte dos gêneros, distribuição de cardinalidade
  (0–3), 8 combinações, correlação entre rótulos e das features com cada
  gênero, taxas por categoria, regras de fronteira e quantificação dos flips de
  rótulo (~3–4%).
- `CatBoostClassifier` com `loss_function='MultiLogloss'`, alvo 2D, features
  categóricas nativas (`music_style`, `director_fame`), sem one-hot e sem
  padronização, mantendo todas as 10 preditoras.
- Validação cruzada `StratifiedKFold(3)` estratificada pela combinação dos
  rótulos; grade com 4 combinações (`depth` 4/6 × `learning_rate` 0,08/0,12),
  300 iterações, `l2_leaf_reg=3`, `boosting_type='Plain'`, otimizando F1 macro.
  Melhor configuração: `depth=6`, `learning_rate=0.08`.
- Avaliação no holdout 400 filmes: F1 macro 0,9208 ± (CV 0,9242 ± 0,0050), F1
  micro 0,9241, subset accuracy 88,00%, hamming loss 0,0400, precisão macro
  87,19%, revocação macro 97,58%, ROC-AUC macro 0,9791, PR-AUC macro 0,9031;
  métricas por gênero (ação F1 0,9492, comédia 0,9217, romance 0,8916).
- Baselines: prever 0 (subset accuracy 42,25%, F1 macro 0) e regras de limiar
  aprendidas no treino (subset 89,50%, F1 macro 0,9330, F1 micro 0,9340),
  evidenciando o teto imposto pelo ruído de rótulo.
- Análise de trade-off de limiares (melhor limiar diagnóstico 0,22 no teste),
  matrizes de confusão, curvas ROC/PR, cardinalidade prevista vs real.
- Interpretabilidade: importância nativa do CatBoost normalizada e permutação
  no teste com queda de F1 macro e por gênero; destaque para violência, humor,
  cena romântica e densidade de diálogo; seis features sem sinal relevante.
- Relatório `reports/relatorio.md`, 8 figuras, `metricas.json`,
  `busca_hiperparametros.csv`, `metricas_por_rotulo.csv`,
  `importancias_catboost.csv`, `importancias_permutacao.csv`, `limiares.csv` e
  `predicoes_teste.csv`, tudo gerado por código.
- CLI `filmes resumo | treinar | relatorio | prever`, persistência nativa
  `models/modelo.cbm` + `model_card.json`, 108 testes, Ruff, notebook
  executável e CI em Python 3.10–3.13.
- Rascunho de post para LinkedIn em `docs/post-linkedin.md` e documentação do
  dataset em `data/README.md`.

[0.1.0]: https://github.com/diegobelarmino/catboost-classificacao-filmes/releases/tag/v0.1.0
