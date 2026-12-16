# Classificação multirrótulo de gêneros de filmes com CatBoost

Modelo de classificação **multirrótulo** com `CatBoostClassifier` para prever três gêneros que podem coexistir no mesmo filme: **ação** (`is_action`), **comédia** (`is_comedy`) e **romance** (`is_romance`). Dataset do desafio da jornada de IA da [Rocketseat](https://app.rocketseat.com.br/projects/desenvolvimento-de-ia-ensemble-catboost?module_slug=desafio-cat-boost): 2.000 filmes, 10 variáveis preditoras e 3 alvos binários. Todas as features disponíveis foram mantidas.

## Resumo executivo

| Item | Resultado |
| --- | --- |
| Base | 2.000 filmes (1.600 treino / 400 teste), 10 preditoras e 3 alvos |
| Rótulos | Ação: 558 (27,90%); Comédia: 534 (26,70%); Romance: 400 (20,00%) |
| Estrutura multirrótulo | 844 filmes sem gênero (42,20%); 15,60% com 2 ou 3; 0,746 rótulos por filme em média |
| CatBoost escolhido | MultiLogloss; depth 6; learning_rate 0,08; 300 iterações; l2_leaf_reg 3,00; boosting Plain; limiar 0,50 |
| F1 macro (validação cruzada 3-fold) | 0,9242 ± 0,0050 |
| F1 macro (teste, limiar 0,50) | **0,9208** |
| F1 micro (teste) | 0,9241 |
| Subset accuracy (teste) | **88,00%** |
| Hamming loss (teste) | 0,0400 |
| Precisão / revocação macro (teste) | 87,19% / 97,58% |
| ROC-AUC macro / PR-AUC macro (teste) | 0,9791 / 0,9031 |
| Baseline: prever 0 nos três gêneros | subset accuracy 42,25%, F1 macro 0,0000, hamming 0,2483 |
| Baseline: regras de limiar (aprendidas no treino) | subset accuracy 89,50%, F1 macro 0,9330, F1 micro 0,9340 |

> **Achado que muda a leitura:** o dataset é sintético e os gêneros seguem regras quase determinísticas: **ação** aparece quando `violence_level` passa de ~7,01; **comédia** quando `humor_level` passa de ~7,01; **romance** exige `has_romantic_scene = 1` e `dialogue_density` acima de ~3,01. Cerca de 3%–4% dos rótulos em cada gênero são flips aleatórios (~211 decisões de 6.000), então existe um teto de Bayes e uma regra simples já o alcança: no teste, as regras aprendidas só no treino atingem subset accuracy 89,50% e F1 macro 0,9330. O CatBoost atinge 88,00% e 0,9208: fica 1,50 pontos percentuais abaixo da regra em subset accuracy e fica 0,0121 abaixo da regra em F1 macro. As métricas altas confirmam que o pipeline aprendeu o problema, mas **não** que as features 'de cinema' têm significado causal — `explosions_count`, duração, elenco, superestrelas, trilha e fama do diretor são praticamente ruído neste gerador.

## 1. Dados e qualidade

| Item | Valor |
| --- | --- |
| Arquivo | `data/raw/movies.csv` |
| Dimensões | 2.000 × 13 colunas |
| Colunas | 10 preditoras (8 numéricas/binárias + 2 categóricas) + 3 alvos binários |
| Valores ausentes | 0 |
| Duplicatas | 0 |
| Faixas numéricas | duração 80–180 min; elenco 2–20; explosões 0–6; diálogo 0,50–6,42; humor 0,00–10,00; violência 0,01–9,99 |
| Categóricas | music_style: acoustic, electronic, jazz, orchestral, pop; director_fame: high, low, medium |
| Binárias | has_superstars: 780 positivos; has_romantic_scene: 982 positivos |

Não há nulos nem duplicatas e todos os domínios passam na validação. Nenhuma linha ou coluna foi descartada: o enunciado exige usar todas as features disponíveis, e as seis variáveis sem sinal aparente (duração, elenco, superestrelas, explosões, trilha e fama do diretor) permanecem no modelo e são avaliadas na seção de importância.

## 2. Análise exploratória

### 2.1 Estrutura multirrótulo

| Gêneros no filme | Registros | Proporção |
| --- | --- | --- |
| 0 | 844 | 42,20% |
| 1 | 844 | 42,20% |
| 2 | 288 | 14,40% |
| 3 | 24 | 1,20% |

| Combinação | Registros | Proporção |
| --- | --- | --- |
| Sem gênero | 844 | 42,20% |
| Ação | 323 | 16,15% |
| Comédia | 304 | 15,20% |
| Romance | 217 | 10,85% |
| Ação+Comédia | 129 | 6,45% |
| Ação+Romance | 82 | 4,10% |
| Comédia+Romance | 77 | 3,85% |
| Ação+Comédia+Romance | 24 | 1,20% |

| Correlação entre rótulos | Ação | Comédia | Romance |
| --- | --- | --- | --- |
| Ação | 1,000 | 0,010 | -0,016 |
| Comédia | 0,010 | 1,000 | -0,016 |
| Romance | -0,016 | -0,016 | 1,000 |

A maioria dos filmes tem 0 gênero (42,20%) ou 1 gênero; 15,60% têm 2 ou 3. As correlações entre os rótulos são próximas de zero, então os gêneros são praticamente independentes no gerador — um cenário de classificação multirrótulo, não de multiclasse. As figuras `figuras/01_balanceamento.png` e `figuras/02_combinacoes_rotulos.png` mostram a distribuição.

### 2.2 Features numéricas: correlação e separação

| Feature | Ação | Comédia | Romance |
| --- | --- | --- | --- |
| Duração (min) | 0,023 | -0,031 | 0,009 |
| Elenco | -0,015 | 0,045 | 0,041 |
| Superestrelas | 0,031 | -0,012 | -0,013 |
| Explosões | -0,012 | 0,003 | 0,007 |
| Densidade de diálogo | -0,016 | -0,010 | 0,431 |
| Cena romântica | -0,047 | -0,000 | 0,509 |
| Nível de humor | -0,004 | 0,736 | -0,021 |
| Nível de violência | 0,748 | 0,001 | 0,000 |

A tabela de correlação (Pearson; ponto-bisserial para as binárias) é um retrato quase perfeito do gerador: `violence_level` correlaciona 0,748 com ação; `humor_level` correlaciona 0,736 com comédia; `dialogue_density` (0,431) e `has_romantic_scene` (0,509) correlacionam com romance. As outras seis features ficam perto de zero nos três gêneros. Em particular, **`explosions_count` não prediz ação** (correlação -0,012) e **`has_superstars` não prediz ação** (0,031), apesar do nome. As figuras `figuras/03_distribuicoes_por_rotulo.png` e `figuras/04_correlacao_alvo.png` detalham esse padrão.

### 2.3 Categóricas: trilha sonora e fama do diretor

**Trilha sonora**

| Categoria | Registros | Taxa de ação | Taxa de comédia | Taxa de romance |
| --- | --- | --- | --- | --- |
| acoustic | 391 | 26,09% | 28,39% | 17,65% |
| electronic | 380 | 27,63% | 24,74% | 19,74% |
| jazz | 413 | 27,60% | 26,63% | 16,46% |
| orchestral | 393 | 28,50% | 27,99% | 21,88% |
| pop | 423 | 29,55% | 25,77% | 24,11% |

**Fama do diretor**

| Categoria | Registros | Taxa de ação | Taxa de comédia | Taxa de romance |
| --- | --- | --- | --- | --- |
| high | 401 | 29,18% | 25,69% | 21,20% |
| low | 787 | 29,48% | 26,56% | 19,57% |
| medium | 812 | 25,74% | 27,34% | 19,83% |

As taxas por categoria oscilam pouco em torno das taxas globais (ação 27,9%, comédia 26,7%, romance 20,0%), sem direção consistente. São features mantidas por exigência do enunciado, mas sem sinal preditivo relevante nesta base.

### 2.4 Regras de fronteira e ruído de rótulo

| Gênero | Regra observada na base inteira | Positivos fora da regra | Negativos dentro da regra |
| --- | --- | --- | --- |
| Ação | `violence_level >= 7.01` | 0 | 61 |
| Comédia | `humor_level >= 7.01` | 0 | 67 |
| Romance | `has_romantic_scene == 1 e dialogue_density >= 3.01` | 0 | 83 |

Os cortes são quase determinísticos: nenhum positivo cai abaixo do corte em ação e comédia, e não há romance sem cena romântica. Os negativos que estão dentro da regra (61 em ação, 67 em comédia, 83 em romance; ~3,5% das decisões de rótulo) são incompatíveis com as features e se comportam como **flips aleatórios** — as correlações entre eles são próximas de zero e apenas 6 filmes têm dois flips. Nenhum modelo pode prever o flip; o teto é prever positivo em toda a região da regra, o que a seção 5 explora com um baseline aprendido só no treino.

## 3. Preparação e metodologia

- **Features:** as 10 variáveis do enunciado — 8 numéricas/binárias e 2 categóricas (`music_style`, `director_fame`). Nenhuma foi descartada.
- **CatBoost nativo:** `cat_features=['music_style', 'director_fame']`; CatBoost trata categóricas com target statistics/combinações, então não há one-hot nem padronização. A matriz de entrada tem 10 colunas.
- **Multirrótulo:** o alvo é uma matriz 1600 × 3 (ação, comédia, romance) e a perda é `MultiLogloss`; o modelo devolve uma probabilidade por gênero e cada uma é comparada ao limiar 0,5. Gêneros podem ser previstos juntos.
- **Divisão:** holdout estratificado 80% treino / 20% teste (`random_state=42`), usando a combinação dos três rótulos como estrato (8 combinações). A validação cruzada usa `StratifiedKFold(3)` dentro do treino.
- **Busca de hiperparâmetros:** grade pequena com 4 combinações: `depth` ∈ {4, 6} × `learning_rate` ∈ {0,08, 0,12}; 300 iterações, `l2_leaf_reg=3`, `boosting_type='Plain'`, semente 42, 4 threads. A métrica de seleção é o **F1 macro** (peso igual para os três gêneros).
- **Avaliação final:** uma única passada no teste com limiar 0,5. Métricas: subset accuracy (filme exatamente certo nos três gêneros), hamming loss (fração de decisões erradas), F1 micro/macro, precisão/revocação macro, ROC-AUC macro e PR-AUC macro, além de precisão, revocação, especificidade e F1 por gênero.
- **Baselines:** (a) prever 0 nos três gêneros; (b) regra de limiar com cortes estimados **somente no treino** (mínimo positivo de violência, humor e densidade de diálogo em romance com cena romântica).
- **Interpretabilidade:** importância nativa do CatBoost e importância por permutação no teste (queda de F1 macro e por gênero), que mede contribuição preditiva real sem one-hot.
- **Limiar:** 0,5 é o padrão técnico; a tabela e o gráfico de limiares mostram o trade-off. O melhor limiar por F1 macro no teste é diagnóstico, não critério de escolha do modelo.

## 4. Seleção do modelo (validação cruzada)

| Posição | Profundidade | Learning rate | Iterações | F1 macro CV | Desvio | Subset acc. CV | Hamming CV | Tempo médio (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 6 | 0,08 | 300 | 0,9242 | 0,0050 | 88,75% | 0,0385 | 23,3 |
| 2 | 4 | 0,08 | 300 | 0,9240 | 0,0040 | 88,75% | 0,0387 | 14,7 |
| 3 | 6 | 0,12 | 300 | 0,9221 | 0,0027 | 88,80% | 0,0393 | 22,7 |
| 4 | 4 | 0,12 | 300 | 0,9217 | 0,0051 | 88,40% | 0,0398 | 16,4 |

Melhor combinação: `depth=6`, `learning_rate=0,08`, 300 iterações. F1 macro de validação cruzada: **0,9242 ± 0,0050** (4 candidatos em 3 folds; tabela completa em `reports/busca_hiperparametros.csv`).

A diferença entre as quatro combinações é pequena: a fronteira do problema é quase determinística e qualquer árvore com profundidade 4–6 aprende os cortes. A busca serve para escolher uma configuração reprodutível, não para sugerir ganho grande de otimização. O treino completo de 300 iterações leva dezenas de segundos em CPU; `boosting_type='Plain'` foi escolhido por ser mais rápido que `Ordered` com desempenho praticamente igual neste tamanho.

## 5. Avaliação final no conjunto de teste

| Métrica | CatBoost (teste, limiar 0,50) | Baseline: prever 0 | Baseline: regras do treino |
| --- | --- | --- | --- |
| Subset accuracy (filme exato) | 88,00% | 42,25% | 89,50% |
| Hamming loss | 0,0400 | 0,2483 | 0,0350 |
| F1 micro | 0,9241 | 0,0000 | 0,9340 |
| F1 macro | 0,9208 | 0,0000 | 0,9330 |
| Precisão macro | 87,19% | 0,00% | 87,70% |
| Revocação macro | 97,58% | 0,00% | 99,69% |
| ROC-AUC macro | 0,9791 | 0,5000 | — |
| PR-AUC macro | 0,9031 | 0,2483 | — |

| Gênero | Suporte | Previstos | TP | FP | FN | TN | Precisão | Revocação | F1 | Especificidade | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ação | 112 | 124 | 112 | 12 | 0 | 276 | 90,32% | 100,00% | 0,9492 | 95,83% | 0,9804 | 0,9160 |
| Comédia | 107 | 123 | 106 | 17 | 1 | 276 | 86,18% | 99,07% | 0,9217 | 94,20% | 0,9743 | 0,8915 |
| Romance | 79 | 87 | 74 | 13 | 5 | 308 | 85,06% | 93,67% | 0,8916 | 95,95% | 0,9827 | 0,9019 |

No teste de 400 filmes, o CatBoost acerta os três gêneros em 88,00% dos casos e erra 0,0400 das decisões de gênero (hamming loss). A revocação macro é 97,58%: o modelo quase nunca deixa de marcar um gênero presente, ao custo de marcar gêneros a mais na região de fronteira (precisão macro 87,19%). O baseline 'prever 0' acerta 42,25% porque 42% dos filmes não têm gênero, mas tem F1 macro zero; o baseline de regras aprendido no treino atinge 89,50% de subset accuracy e 0,9330 de F1 macro.

A comparação por gênero com a regra (F1): Ação 0,9492 vs 0,9532; Comédia 0,9217 vs 0,9217; Romance 0,8916 vs 0,9240. As duas abordagens erram basicamente os mesmos rótulos ruidosos; a regra é mais transparente, enquanto o CatBoost é mais flexível para dados reais futuros.

### 5.1 Curvas, matrizes e trade-off de limiar

As curvas ROC e precisão-revocação por gênero estão em `figuras/05_curvas_roc_pr.png`; as matrizes de confusão em `figuras/06_matrizes_confusao.png`. O limiar global que maximiza o F1 macro no teste é 0,22 (F1 macro 0,9316, subset accuracy 89,25%, hamming 0,0358), apenas como diagnóstico; o modelo avaliado usa 0,50 de forma consistente com a validação cruzada. A figura `figuras/07_metricas_por_limiar.png` mostra o trade-off.

| Limiar | F1 macro | F1 micro | Subset acc. | Hamming | F1 ação | F1 comédia | F1 romance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0,30 | 0,9274 | 0,9291 | 88,75% | 0,0375 | 0,9492 | 0,9217 | 0,9112 |
| 0,40 | 0,9230 | 0,9258 | 88,25% | 0,0392 | 0,9492 | 0,9217 | 0,8982 |
| 0,50 | 0,9208 | 0,9241 | 88,00% | 0,0400 | 0,9492 | 0,9217 | 0,8916 |
| 0,60 | 0,9161 | 0,9204 | 87,75% | 0,0417 | 0,9492 | 0,9211 | 0,8780 |
| 0,70 | 0,8929 | 0,9010 | 86,00% | 0,0500 | 0,9391 | 0,9107 | 0,8289 |

A cardinalidade média real é 0,745 gêneros por filme e a prevista é 0,835. A taxa de filmes sem nenhum gênero é 42,25% no real e 37,00% no previsto: o modelo prefere marcar gênero a mais a deixar de marcar um gênero presente, comportamento coerente com o ruído de rótulo e com o limiar 0,5.

## 6. Interpretação do modelo

### 6.1 Importância das features

| Feature | Importância nativa normalizada (soma = 1) |
| --- | --- |
| Nível de violência | 0,2621 |
| Nível de humor | 0,2507 |
| Densidade de diálogo | 0,1396 |
| Cena romântica | 0,1346 |
| Fama do diretor | 0,0582 |
| Trilha sonora | 0,0468 |
| Duração (min) | 0,0394 |
| Elenco | 0,0324 |
| Explosões | 0,0221 |
| Superestrelas | 0,0140 |

| Feature | Queda F1 macro | Desvio | Queda F1 ação | Queda F1 comédia | Queda F1 romance |
| --- | --- | --- | --- | --- | --- |
| Nível de violência | 0,2195 | 0,0095 | 0,6639 | 0,0000 | -0,0053 |
| Nível de humor | 0,2156 | 0,0044 | 0,0045 | 0,6487 | -0,0063 |
| Cena romântica | 0,1531 | 0,0128 | 0,0000 | 0,0000 | 0,4592 |
| Densidade de diálogo | 0,1501 | 0,0123 | 0,0009 | -0,0013 | 0,4508 |
| Explosões | 0,0061 | 0,0018 | 0,0000 | 0,0034 | 0,0149 |
| Elenco | 0,0027 | 0,0024 | 0,0099 | 0,0019 | -0,0037 |
| Trilha sonora | 0,0018 | 0,0022 | 0,0000 | 0,0000 | 0,0054 |
| Superestrelas | 0,0005 | 0,0017 | 0,0000 | 0,0000 | 0,0014 |
| Fama do diretor | 0,0004 | 0,0024 | 0,0072 | 0,0038 | -0,0099 |
| Duração (min) | -0,0014 | 0,0018 | -0,0016 | 0,0009 | -0,0035 |

A figura `figuras/08_importancias.png` compara a importância nativa do CatBoost com a permutação no teste. As features que mais derrubam o F1 macro ao serem permutadas são: `violence_level` (0,220), `humor_level` (0,216), `has_romantic_scene` (0,153), `dialogue_density` (0,150). A tabela por gênero mostra a especialização: `violence_level` para ação, `humor_level` para comédia e `dialogue_density` + `has_romantic_scene` para romance. As seis features restantes têm queda praticamente nula (ou negativa, ruído de permutação), confirmando que foram mantidas por requisito, não por sinal. A importância nativa do CatBoost distribui algum peso entre variáveis correlacionadas/ruído, por isso a permutação é a leitura mais confiável.

### 6.2 O que o modelo aprendeu: regras de limiar, não 'gramática' de cinema

O baseline de regras usa apenas três condições derivadas do treino: `violence_level >= 7,01` para ação, `humor_level >= 7,02` para comédia e `has_romantic_scene == 1 e dialogue_density >= 3,01` para romance. No teste ele obtém subset accuracy 89,50%, hamming loss 0,0350, F1 macro 0,9330 e F1 micro 0,9340. O CatBoost fica em 88,00% / 0,0400 / 0,9208 / 0,9241 — ou seja, fica 1,50 pontos percentuais abaixo da regra em subset accuracy e fica 0,0121 abaixo da regra em F1 macro. A diferença entre os dois é pequena porque o teto é imposto pelos flips de rótulo: nenhuma combinação de features consegue distinguir o flip aleatório. Em um problema real, esse teste de baseline seria obrigatório antes de adotar um modelo mais caro; aqui ele revela que a maior parte do desempenho vem de duas ou três features, não das dez.

### 6.3 Multirrótulo, combinações e limitações estatísticas

Os gêneros são quase independentes e podem coexistir: 312 filmes têm 2 ou 3 gêneros na base. O `MultiLogloss` compartilha árvores entre os três alvos, o que ajuda quando há padrões comuns, mas aqui os alvos têm fronteiras separadas. As combinações mais raras (os 3 gêneros juntos têm só 24 filmes; no teste, poucos casos) têm estimativas por combinação instáveis, então o relatório prioriza métricas por gênero e agregadas. O teste tem apenas 400 filmes: intervalos de confiança seriam largos e não foram calculados; diferenças de 1–2 pontos percentuais entre CatBoost e regra não devem ser interpretadas como superioridade robusta. Não há atributos demográficos sensíveis nas features, mas `cast_count`, `has_superstars` e `director_fame` podem ser proxies de poder comercial; em uso real, isso exige auditoria de viés e de impacto.

## 7. Limitações e recomendações

- **Dados sintéticos:** as regras de limiar e os flips aleatórios são artefatos do gerador do desafio. O desempenho não deve ser generalizado para catálogos reais de filmes.
- **Ruído de rótulo:** ~3–4% por gênero são incompatíveis com as features. Isso cria um teto de Bayes (~89,5–90% de subset accuracy) que o modelo já alcança; mais capacidade de modelo não resolve o ruído.
- **Features nominais sem sinal:** duração, elenco, superestrelas, explosões, trilha e fama do diretor são praticamente ruído nesta base. As duas últimas são categóricas nominais; CatBoost as usa, mas sem ganho relevante.
- **`explosions_count` não prevê ação:** uma surpresa de EDA importante; não assumir que nomes de colunas correspondem ao processo gerador.
- **Avaliação única:** holdout aleatório de 400 filmes, uma única semente. Não há validação temporal, externa nem intervalos de confiança; a estratificação preserva as 8 combinações, mas as mais raras têm poucos casos.
- **Grade pequena:** 4 combinações em 3 folds. CatBoost tem muitos hiperparâmetros; o objetivo foi validar o pipeline completo, não esgotar a busca. A conclusão de teto não muda com ajuste fino.
- **Limiar 0,5 sem custo de negócio:** sem custos de falso positivo (rotular gênero a mais) e falso negativo (esconder gênero), o limiar ótimo é indefinido. Calibre probabilidades (Platt/isotônica) e escolha o limiar por custo ou capacidade de catálogo.
- **Baseline de regras:** as regras são aprendidas só no treino, mas a forma das regras foi inspirada na EDA da base inteira; em um projeto produtivo, a definição da família de regras deve ser feita antes do teste.
- **Fairness e uso responsável:** sem atributos demográficos, mas com proxies de celebridade/elenco e risco de estereótipos de gênero cinematográfico; usar apenas com revisão humana e auditoria.
- **Próximos passos:** validar em dados reais rotulados, comparar com regressão logística/árvore única (baselines mais simples), calibrar probabilidades, reportar intervalos de confiança e explicar decisões individuais com SHAP ou contribuições do CatBoost.

## 8. Reprodutibilidade

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,notebook]"
filmes resumo
filmes treinar
filmes relatorio
filmes prever --duracao 130 --elenco 12 --superestrelas 1 --explosoes 2 --trilha orchestral --fama-diretor high --densidade-dialogo 4.0 --cena-romantica 1 --humor 8.5 --violencia 8.5
pytest
ruff check .
```

Artefatos gerados: `reports/relatorio.md`, `reports/metricas.json`, `reports/busca_hiperparametros.csv`, `reports/metricas_por_rotulo.csv`, `reports/importancias_catboost.csv`, `reports/importancias_permutacao.csv`, `reports/limiares.csv`, `reports/predicoes_teste.csv` e `reports/figuras/` (8 PNGs). O modelo nativo é salvo em `models/modelo.cbm` com `models/model_card.json` por `filmes treinar`.

## 9. Conclusão

O CatBoostClassifier multirrótulo com as 10 features atinge F1 macro 0,9208, F1 micro 0,9241, subset accuracy 88,00% e hamming loss 0,0400 no teste, contra F1 macro zero do baseline ingênuo e 0,9330 de F1 macro da regra de limiar simples. O resultado é excelente para o desafio e, ao mesmo tempo, humilde: o dataset tem regras determinísticas com ruído, e o modelo aprende basicamente três cortes (violência, humor, cena romântica + diálogo). As outras seis features não agregam sinal mensurável. Para um portfólio, o projeto demonstra o ciclo completo de classificação multirrótulo com CatBoost, validação, métricas adequadas e análise crítica do teto de desempenho; para produção em cinema real, ainda são necessários dados não sintéticos, validação externa, calibração e auditoria.

## Figuras

### balanceamento

![balanceamento](figuras/01_balanceamento.png)

### combinacoes

![combinacoes](figuras/02_combinacoes_rotulos.png)

### distribuicoes

![distribuicoes](figuras/03_distribuicoes_por_rotulo.png)

### correlacoes

![correlacoes](figuras/04_correlacao_alvo.png)

### curvas

![curvas](figuras/05_curvas_roc_pr.png)

### matrizes

![matrizes](figuras/06_matrizes_confusao.png)

### limiares

![limiares](figuras/07_metricas_por_limiar.png)

### importancias

![importancias](figuras/08_importancias.png)
