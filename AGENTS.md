# AGENTS.md

Instruções para agentes que trabalharem neste repositório.

## Comandos

```bash
pip install -e ".[dev,notebook]"
filmes resumo
filmes treinar
filmes relatorio
filmes prever --duracao 130 --elenco 12 --superestrelas 1 --explosoes 2 \
  --trilha orchestral --fama-diretor high --densidade-dialogo 4.0 \
  --cena-romantica 1 --humor 8.5 --violencia 8.5
pytest
ruff check .
ruff format --check .
```

## Regras

- **Nunca descartar features:** o enunciado exige as 10 preditoras
  (`PREDITORAS` em `src/filmes/dados.py`). Seis delas não têm sinal neste
  gerador; isso é documentado, não motivo para remoção.
- **É classificação multirrótulo, não multiclasse:** os alvos são
  `ALVOS = ["is_action", "is_comedy", "is_romance"]` em matriz 2D; use
  `loss_function='MultiLogloss'` e uma probabilidade por gênero. Não transformar
  as 8 combinações em uma única classe sem justificativa.
- **O teste é sagrado:** `validar_cruzado`, escolha de hiperparâmetros, limiar e
  features rodam apenas no treino/validação. O holdout 80/20 é avaliado uma vez;
  o melhor limiar por F1 macro no teste é diagnóstico, não critério de escolha.
- **Sempre comparar com dois baselines:** (a) prever 0 nos três gêneros;
  (b) regras de limiar com cortes estimados **somente no treino**
  (`baseline_regras`). O baseline de regras é o teto interpretável por causa dos
  flips de rótulo.
- **A base é a oficial do desafio e não é modificada**
  (`data/raw/movies.csv`, SHA-256
  `e5a1c2229c5bbb1db5fee56f2f3504f3b6ef48c63ebfe3ecb64b61a0e78629fb`).
  Não gerar dados sintéticos no fluxo principal.
- **Não reportar acurácia de rótulo isolada:** use subset accuracy, hamming
  loss, F1 macro/micro, precisão/revocação macro, ROC-AUC/PR-AUC macro e
  métricas por gênero. Acurácia por rótulo de "prever 0" é alta e enganosa.
- **Regras de fronteira conhecidas:** ação ⇔ `violence_level >= ~7,01`; comédia
  ⇔ `humor_level >= ~7,01`; romance ⇔ `has_romantic_scene == 1` e
  `dialogue_density >= ~3,01`. ~3–4% dos rótulos por gênero são flips aleatórios.
  O relatório deve continuar comparando CatBoost com a regra e explicando que
  mais capacidade não supera o ruído.
- **`explosions_count` não prediz ação** (correlação ~-0,012), apesar do nome;
  não introduzir afirmações causais sobre nomes de colunas.
- **Nenhum número à mão no relatório:** tudo vem de `src/filmes/relatorio.py` a
  partir dos dados e do modelo; o relatório é regenerado pela CI.
- **Fairness:** não há atributos demográficos sensíveis, mas elenco,
  superestrelas e fama do diretor podem ser proxies de poder comercial; não
  afirmar que o modelo é "justo" sem auditoria.
- **Mudança de comportamento exige teste.** O notebook e o relatório são
  executados pela CI; mantenha ambos executáveis e formatados com Ruff (Ruff
  também verifica `.ipynb`).
- **Dependências:** antes de adicionar/atualizar pacote, verificar versão
  estável atual, changelog/breaking changes e vulnerabilidades (pip-audit /
  OSV). `catboost`, `pandas`, `scikit-learn` e `matplotlib` já estão fixados no
  `pyproject.toml`; não introduzir nova dependência sem necessidade.

## Estrutura

```text
src/filmes/dados.py        leitura, validação, resumo, combinações de rótulos
src/filmes/perfil.py       balanceamento, cardinalidade, correlações, regras
src/filmes/features.py     matriz X/y e linha de predição
src/filmes/avaliacao.py    métricas multirrótulo, limiares, subgrupos
src/filmes/modelo.py       CatBoost, CV, treino, importâncias, baseline regras
src/filmes/graficos.py     8 figuras Agg
src/filmes/persistencia.py modelo.cbm + model_card.json
src/filmes/relatorio.py    relatório e artefatos
src/filmes/cli.py          argparse
```

## Armadilhas conhecidas

- `allow_writing_files=False` em `criar_modelo` evita criar `catboost_info/` no
  repositório; mantenha.
- `CatBoostClassifier` com `MultiLogloss` devolve `predict_proba` n × 3 na ordem
  de `ALVOS`; `predict` devolve 0/1, mas a avaliação usa limiar explícito
  (`prever_rotulos`). Não confundir `classes_` [0, 1, 2] com os três gêneros.
- `music_style` e `director_fame` são `str`/object; CatBoost aceita nativamente
  via `cat_features`. Não converter para código numérico sem justificativa.
- `test_tabela_limiares` usa probabilidades constantes e classes únicas; AUC pode
  ser NaN. `_fixo`/`_pct` já formatam `nan` como `n/d`.
- O split estratifica pela combinação dos rótulos (`combinacao_rotulos`), não
  por um único alvo; as combinações mais raras têm 24 filmes na base inteira.
- A busca em grade roda 4 candidatos × 3 folds × 300 iterações; em máquinas
  lentas pode levar vários minutos. `thread_count=4` é o padrão da CLI.
- O relatório usa `figuras=False` em teste para pular PNGs, mas ainda pode gerar
  `metricas.json` se `salvar_extras=True`; a CI confere os 8 PNGs e os CSVs.
- Não use `CatBoostClassifier(...).save_model` sem extensão `.cbm`; o carregador
  espera `models/modelo.cbm` e `models/model_card.json`.
