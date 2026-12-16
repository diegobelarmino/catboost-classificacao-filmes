# Dataset

`raw/movies.csv` é o dataset de filmes do desafio **Classificação Multirrótulo com
CatBoost** da Rocketseat: 2.000 registros, 10 variáveis preditoras e 3 alvos
binários (`is_action`, `is_comedy`, `is_romance`) que podem coexistir no mesmo
filme.

- Origem: arquivo `movies.csv` fornecido no desafio (compactado na seção de
  recursos da Rocketseat e extraído localmente).
- SHA-256 do arquivo versionado: `e5a1c2229c5bbb1db5fee56f2f3504f3b6ef48c63ebfe3ecb64b61a0e78629fb`
- 2.000 registros, 13 colunas (10 features + 3 targets), sem valores ausentes e
  sem duplicatas.
- Distribuição dos rótulos: ação 558 (27,9%), comédia 534 (26,7%), romance 400
  (20,0%). 844 filmes (42,2%) não têm nenhum dos três gêneros; 288 (14,4%) têm
  dois gêneros e 24 (1,2%) têm os três.

O arquivo não é modificado pelo projeto. Validação, EDA e modelagem acontecem
em memória no pacote `filmes`.
