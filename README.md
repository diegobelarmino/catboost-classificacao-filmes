# Classificação multirrótulo de gêneros de filmes com CatBoost

[![CI](https://github.com/diegobelarmino/catboost-classificacao-filmes/actions/workflows/ci.yml/badge.svg)](https://github.com/diegobelarmino/catboost-classificacao-filmes/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Resolução completa do desafio **Classificação Multirrótulo com CatBoost** da
[Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-ensemble-catboost?module_slug=desafio-cat-boost):
2.000 filmes, 10 variáveis preditoras e 3 gêneros que podem coexistir no mesmo
filme — **ação** (`is_action`), **comédia** (`is_comedy`) e **romance**
(`is_romance`).

O projeto usa todas as features disponíveis e vai além do mínimo: validação de
qualidade, EDA narrada, CatBoost nativo para categóricas com `MultiLogloss`,
holdout estratificado pela combinação dos rótulos, validação cruzada, baselines
(zeros e regras), avaliação por gênero e agregada, trade-off de limiar,
importância nativa e por permutação, relatório gerado por código, notebook
executável, CLI e publicação do modelo.

📄 **Relatório completo:** [`reports/relatorio.md`](reports/relatorio.md)
💼 **Rascunho de post para o LinkedIn:** [`docs/post-linkedin.md`](docs/post-linkedin.md)

## Resultados

| Métrica | Valor |
| --- | --- |
| Base | 2.000 filmes (1.600 treino / 400 teste), 10 preditoras + 3 alvos |
| Rótulos | Ação 558 (27,90%), Comédia 534 (26,70%), Romance 400 (20,00%) |
| Estrutura multirrótulo | 844 filmes sem gênero (42,20%); 312 com 2 ou 3; 0,746 rótulos/filme |
| Modelo | `CatBoostClassifier` com `MultiLogloss`; depth 6; learning_rate 0,08; 300 iterações; `l2_leaf_reg=3`; `boosting_type='Plain'`; limiar 0,50 |
| F1 macro (validação cruzada 3-fold) | 0,9242 ± 0,0050 |
| F1 macro (teste) | **0,9208** |
| F1 micro (teste) | 0,9241 |
| Subset accuracy (filme exato) | **88,00%** |
| Hamming loss | **0,0400** |
| Precisão / revocação macro | 87,19% / 97,58% |
| ROC-AUC macro / PR-AUC macro | **0,9791** / 0,9031 |
| Baseline: prever 0 nos três gêneros | subset accuracy 42,25%, F1 macro 0,0000, hamming 0,2483 |
| Baseline: regras de limiar (aprendidas no treino) | subset accuracy 89,50%, F1 macro 0,9330, F1 micro 0,9340 |

Por gênero no teste:

| Gênero | Suporte | Precisão | Revocação | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ação | 112 | 90,32% | 100,00% | 0,9492 | 0,9804 | 0,9160 |
| Comédia | 107 | 86,18% | 99,07% | 0,9217 | 0,9743 | 0,8915 |
| Romance | 79 | 85,06% | 93,67% | 0,8916 | 0,9827 | 0,9019 |

### O achado que muda a leitura

O dataset é sintético e os gêneros seguem **regras de limiar quase
determinísticas**:

- **Ação:** `violence_level >= 7,01`
- **Comédia:** `humor_level >= 7,01`
- **Romance:** `has_romantic_scene == 1` e `dialogue_density >= 3,01`

Cerca de **3–4% dos rótulos em cada gênero são flips aleatórios** (~211 decisões
de 6.000), incompatíveis com qualquer feature. Existe, portanto, um teto de
Bayes: uma regra simples já atinge **89,50% de subset accuracy e 0,9330 de F1
macro** no teste. O CatBoost chega a **88,00% e 0,9208** — fica 1,50 pontos
percentuais e 0,0121 abaixo da regra, dentro da variação esperada de um teste
com 400 filmes.

Isso não invalida o desafio: o pipeline aprende corretamente um problema
multirrótulo, com classes coexistentes e desbalanceadas, e escolhe uma fronteira
suave onde há ruído. Mas o resultado **não** significa que o modelo aprendeu
"gramática de cinema": `duration_minutes`, `cast_count`, `has_superstars`,
`explosions_count`, `music_style` e `director_fame` são praticamente ruído neste
gerador. Em particular, `explosions_count` **não** prediz ação (correlação
-0,012), apesar do nome.

O limiar global que maximiza o F1 macro no teste é 0,22 (F1 macro 0,9316), mas
é apenas diagnóstico; o modelo usa 0,50 de forma consistente com a validação.
Em produção, o limiar deve depender do custo de errar cada gênero.

## O que foi feito

- **Dados e qualidade:** leitura sem alterar o CSV, validação de tipos, faixas e
  domínios; checagem de nulos e duplicatas (zero); diagnóstico de todas as
  features, inclusive as seis sem sinal.
- **Análise exploratória:** suporte e proporção de cada gênero, distribuição da
  cardinalidade (0 a 3 gêneros), as 8 combinações possíveis, correlação entre
  rótulos (~0, independentes), correlação das numéricas com cada gênero, taxas
  por `music_style` e `director_fame`, regras de fronteira e quantificação do
  ruído de rótulo.
- **Modelagem multirrótulo:** matriz de alvos 1600 × 3, `CatBoostClassifier`
  com `loss_function='MultiLogloss'`, `cat_features=['music_style',
  'director_fame']` (sem one-hot, sem padronização), sem descartar features.
- **Validação:** split 80/20 estratificado pela combinação dos três rótulos
  (8 estratos, `random_state=42`); `StratifiedKFold(3)` no treino; grade com 4
  combinações (`depth` 4/6 × `learning_rate` 0,08/0,12), 300 iterações; seleção
  por F1 macro.
- **Avaliação:** subset accuracy, hamming loss, F1 micro/macro, precisão e
  revocação macro, ROC-AUC e PR-AUC macro, além de TP/FP/FN/TN, precisão,
  revocação, especificidade, F1, ROC-AUC e PR-AUC por gênero; matrizes de
  confusão, curvas ROC/PR e tabela de limiares.
- **Baselines:** prever zero em todos os gêneros e regras de limiar estimadas
  **somente no treino**; comparação honesta com o teto interpretável.
- **Interpretabilidade:** importância nativa do CatBoost e importância por
  permutação no teste (queda de F1 macro e por gênero), mostrando a
  especialização: violência → ação, humor → comédia, cena romântica + diálogo →
  romance.
- **Relatório e reprodutibilidade:** `reports/relatorio.md`, 8 figuras, JSON e
  CSVs de métricas/importâncias/limiares/predições, notebook executável, CLI
  `filmes resumo|treinar|relatorio|prever`, persistência nativa `.cbm` +
  `model_card.json`, 108 testes, Ruff e CI em Python 3.10–3.13.

## Como rodar

Requer Python 3.10+.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -e ".[dev,notebook]"

filmes resumo
filmes treinar
filmes relatorio
pytest
ruff check .
ruff format --check .
```

Exemplo de predição (requer `filmes treinar` antes):

```bash
filmes prever --duracao 130 --elenco 12 --superestrelas 1 --explosoes 2 \
  --trilha orchestral --fama-diretor high --densidade-dialogo 4.0 \
  --cena-romantica 1 --humor 8.5 --violencia 8.5
```

Executar o notebook do zero:

```bash
jupyter nbconvert --to notebook --execute notebooks/desafio.ipynb \
  --output notebooks/desafio-executado.ipynb --ExecutePreprocessor.timeout=900
```

`filmes relatorio` e `filmes treinar` rodam a busca completa de 4 combinações
em 3 folds (12 treinos de 300 iterações) e levam alguns minutos em CPU; o
treino usa 4 threads por padrão.

## Estrutura

```text
catboost-classificacao-filmes/
├── .github/
│   ├── workflows/ci.yml           lint, testes, notebook e relatório
│   └── dependabot.yml
├── data/
│   ├── raw/movies.csv             dataset do desafio (não modificado)
│   └── README.md                  origem, hash e resumo
├── docs/
│   └── post-linkedin.md           rascunho de post compartilhando o aprendizado
├── notebooks/
│   └── desafio.ipynb              passo a passo executado pela CI
├── reports/
│   ├── relatorio.md               relatório completo gerado por código
│   ├── metricas.json              métricas, configuração, baselines e subgrupos
│   ├── busca_hiperparametros.csv
│   ├── metricas_por_rotulo.csv
│   ├── importancias_catboost.csv
│   ├── importancias_permutacao.csv
│   ├── limiares.csv
│   ├── predicoes_teste.csv
│   └── figuras/                   8 PNGs
├── src/filmes/
│   ├── dados.py                   leitura, validação, resumo e combinações
│   ├── perfil.py                  EDA: rótulos, correlações, regras de fronteira
│   ├── features.py                matriz X/y e linha de predição
│   ├── avaliacao.py               métricas multirrótulo, limiares e subgrupos
│   ├── modelo.py                  CatBoost, CV, treino, importâncias, baseline regras
│   ├── graficos.py                8 figuras (Agg)
│   ├── persistencia.py            modelo.cbm + model_card.json
│   ├── relatorio.py               relatório Markdown e artefatos
│   └── cli.py                     filmes resumo|treinar|relatorio|prever
├── tests/                         108 testes
├── AGENTS.md
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml
└── README.md
```

## Decisões de método

- **Todas as 10 features permanecem:** requisito do enunciado; as seis sem
  sinal são reportadas como ruído em vez de removidas silenciosamente.
- **CatBoost nativo para categóricas:** `cat_features` evita one-hot e permite
  ao algoritmo explorar combinações de categorias, embora aqui elas não tenham
  sinal.
- **`MultiLogloss` com matriz de alvos:** modela os três gêneros conjuntamente,
  com uma probabilidade por rótulo; a decisão é `prob >= 0,5` por gênero.
- **F1 macro como métrica de seleção:** os três gêneros têm pesos diferentes
  (20% a 28%); a macro dá peso igual a cada gênero e evita que o modelo seja
  julgado apenas por acertar "sem gênero".
- **Estratificação pela combinação dos rótulos:** garante que as combinações
  raras, como os três gêneros juntos (24 filmes), apareçam em treino e teste.
- **Baseline de regras aprendido no treino:** os cortes são mínimos observados
  nos positivos, sem usar o teste; a família de regras foi inspirada na EDA, o
  que está documentado como limitação.
- **Sem reamostragem/SMOTE:** os rótulos são 20–28% positivos e o problema é
  multirrótulo; o custo de criar combinações sintéticas não se justifica neste
  dataset já sintético.
- **Limiar 0,5:** mantido para reprodutibilidade; a análise de limiares mostra
  que o limiar 0,22 maximizaria o F1 macro neste teste, mas escolher limiar no
  teste seria vazamento. Em produção, escolha por custo ou capacidade.
- **Importância por permutação:** evita o viés da importância nativa do
  CatBoost, que distribui peso entre features correlacionadas e ruído.
- **`boosting_type='Plain'`:** mais rápido que `Ordered` e com desempenho
  equivalente neste tamanho; `allow_writing_files=False` evita `catboost_info/`
  no repositório.

## Limitações

- Dataset sintético com regras determinísticas e flips aleatórios de rótulo; os
  resultados não devem ser generalizados para catálogos reais.
- Teste pequeno (400 filmes, uma semente): sem intervalos de confiança; a
  diferença entre CatBoost e a regra simples é dentro do ruído estatístico.
- Seis features não têm sinal mensurável; nomes como `explosions_count` e
  `has_superstars` não correspondem ao gerador — não interpretar como causa.
- Busca de hiperparâmetros propositalmente pequena (4 combinações); o objetivo
  foi validar o ciclo completo e o teto do problema, não esgotar o CatBoost.
- Limiar 0,5 não tem custos de negócio associados; calibração de probabilidades
  e escolha de limiar ficam como próximos passos.
- Sem atributos demográficos sensíveis, mas `cast_count`, `has_superstars` e
  `director_fame` podem ser proxies de poder comercial e exigem auditoria de
  viés em uso real.

## Licença

MIT — veja [`LICENSE`](LICENSE).
