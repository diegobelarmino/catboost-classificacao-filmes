# Post para o LinkedIn — rascunho

> Ajuste o tom e publique com uma imagem da figura
> `reports/figuras/03_distribuicoes_por_rotulo.png` ou
> `reports/figuras/08_importancias.png`. Link do repositório:
> https://github.com/diegobelarmino/catboost-classificacao-filmes

---

Acabei o desafio de **classificação multirrótulo com CatBoost** da Rocketseat:
prever se um filme é de **ação**, **comédia** e/ou **romance**, gêneros que
podem coexistir no mesmo filme.

O dataset tem 2.000 filmes, 10 features (duração, elenco, superestrelas,
explosões, trilha sonora, fama do diretor, densidade de diálogo, cena romântica,
humor e violência) e 3 alvos binários. 42% dos filmes não têm nenhum dos três
gêneros e 15,6% têm dois ou três — ou seja, é um problema multirrótulo de
verdade, não multiclasse.

O que eu fiz:

✅ EDA completa: combinações de rótulos, correlações, taxas por categoria e
diagnóstico de qualidade
✅ `CatBoostClassifier` com `MultiLogloss` e `cat_features` nativas para
`music_style` e `director_fame` — todas as 10 features preservadas
✅ split 80/20 estratificado pela combinação dos rótulos
✅ `StratifiedKFold(3)` + busca de hiperparâmetros otimizando F1 macro
✅ métricas multirrótulo: subset accuracy, hamming loss, F1 micro/macro,
ROC-AUC/PR-AUC e métricas por gênero
✅ dois baselines: prever zero e regras de limiar aprendidas só no treino
✅ análise de limiares, importância nativa e por permutação
✅ relatório gerado por código, 8 figuras, CLI, 108 testes, notebook e CI

Resultado no teste (400 filmes):

📌 F1 macro: 0,9208
📌 F1 micro: 0,9241
📌 subset accuracy: 88,00%
📌 hamming loss: 0,0400
📌 ROC-AUC macro: 0,9791

Mas o aprendizado mais interessante não foi o score: o dataset é sintético e os
gêneros seguem regras quase determinísticas —
`violence_level >= 7,01` para ação, `humor_level >= 7,01` para comédia e
`has_romantic_scene == 1` + `dialogue_density >= 3,01` para romance — com
3–4% de rótulos "flipados" aleatoriamente. Uma regra simples já atinge 89,5% de
subset accuracy e F1 macro 0,9330; o CatBoost chega perto, mas não supera o teto
imposto pelo ruído. As outras seis features são praticamente ruído (inclusive
`explosions_count`, que não prediz ação).

Duas lições que levo deste desafio:
1. Comparar com baselines simples é obrigatório — às vezes o "modelo" aprende
   três cortes e o resto é nome bonito de coluna.
2. Métricas altas sem análise crítica podem esconder um dataset trivial ou
   ruidoso. O relatório mostra o teto, o que o modelo aprendeu e o que não
   generaliza para dados reais.

Código, relatório e notebook:
🔗 https://github.com/diegobelarmino/catboost-classificacao-filmes

#MachineLearning #CatBoost #Multilabel #Classificação #CiênciaDeDados
#Python #Rocketseat #Portfolio
