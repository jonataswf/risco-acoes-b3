# Classificação de risco de ações da B3 com aprendizado de máquina

Sistema que classifica ações da B3 em risco **Baixo**, **Médio** ou **Alto** a partir de
indicadores fundamentalistas, com uma API REST e um painel web para consulta.

Trabalho de Conclusão de Curso do MBA em Engenharia de Software (USP/ESALQ) ·
Jonatas Willian de Freitas.

> A classificação resume a situação financeira descrita pelos indicadores e não é
> recomendação de compra ou de venda de ações.

## Como funciona

1. **Dados:** extrato público da busca avançada do Status Invest (exercício de 2025), com
   616 ações, em `data/raw/`.
2. **Rótulo:** uma regra de pontuação dá de 0 a 18 pontos a cada ação, com base em cinco
   indicadores: Dívida Líquida/EBIT e Liquidez Corrente (peso 3) e ROE, ROIC e Margem
   Líquida (peso 1). Até 5 pontos é risco baixo, de 6 a 12 é médio e acima de 12 é alto.
   Quando a Dívida Líquida/EBIT é negativa, a Margem EBIT decide a pontuação: positiva
   indica caixa líquido (0 ponto) e negativa indica prejuízo operacional (2 pontos).
   As 94 ações sem algum dos cinco indicadores, em geral bancos e seguradoras, ficam de
   fora, e restam 522.
3. **Modelos:** os onze indicadores entram como atributos do Random Forest, do SVM e do
   KNN, comparados com três modelos de referência (classe majoritária, regressão
   logística e árvore de decisão). A mediana, a winsorização (percentis 1% e 99%) e, no
   SVM e no KNN, a escala por quantis ficam dentro de um `Pipeline` do scikit-learn,
   ajustado só com o treino de cada partição.
4. **Sistema:** o melhor modelo é salvo em `ml/artifacts/model.joblib`, servido por uma
   API FastAPI e consultado por um painel em React.

As faixas, os pesos, os cortes e os hiperparâmetros ficam em `ml/config/thresholds.yaml`
e podem ser alterados sem mexer no código.

## Resultados

Validação cruzada aninhada (10 partições externas e 5 internas para a busca em grade),
repetida cinco vezes, com 50 avaliações por modelo:

| Modelo | Acurácia | F1-macro |
|---|---|---|
| **Random Forest** | **0,948** | **0,945** |
| Árvore de decisão | 0,925 | 0,926 |
| SVM | 0,874 | 0,871 |
| KNN | 0,834 | 0,832 |
| Regressão logística | 0,756 | 0,756 |
| Classe majoritária | 0,454 | 0,208 |

O painel mostra os números de uma validação cruzada simples (10 partições) com os
hiperparâmetros finais; por isso eles saem um pouco maiores (Random Forest com 95,2%).

## Limitações

- **O rótulo vem de uma regra, e não de um evento observado.** A regra é uma função
  determinística de indicadores que também entram como atributos. Por isso, as métricas
  medem o quanto o modelo reproduz a regra, e não a capacidade de prever risco real,
  como falência ou queda de preço; a própria regra acertaria 100%.
- **Sem os cinco indicadores da regra,** o Random Forest teve F1-macro de 0,751. Esse
  valor reflete a correlação dos demais indicadores com os da regra (a Margem EBIT,
  inclusive, participa da regra no caso da dívida negativa), e não um aprendizado além
  dela.
- Há um único extrato (exercício de 2025), sem teste em outros períodos, e bancos e
  seguradoras ficam de fora.

## Como executar

### Opção 1: Docker (recomendado)

Pré-requisito: [Docker](https://www.docker.com/) com Docker Compose.

```bash
git clone https://github.com/jonataswf/risco-acoes-b3.git
cd risco-acoes-b3
docker compose up --build
```

- Painel: http://localhost:5173
- API (documentação interativa): http://localhost:8000/docs

O modelo treinado e a base rotulada já estão no repositório; não é preciso treinar antes.

### Opção 2: sem Docker

Pré-requisitos: Python 3.11 a 3.14 e Node.js 20 ou superior. O Python 3.15 ainda não é
suportado, porque as versões do scikit-learn e do pandas usadas no modelo não têm
instalador para ele. Nos comandos para Windows, troque `3.14` pela versão instalada, se
for outra.

API, no primeiro terminal. Linux e macOS:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Windows (PowerShell ou Git Bash):

```powershell
cd backend
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m uvicorn app.main:app --reload
```

Painel, no segundo terminal, em qualquer sistema:

```bash
cd frontend
npm ci
npm run dev
```

Abra http://localhost:5173. Em desenvolvimento, o Vite encaminha `/api` para a API na
porta 8000.

## Treinar de novo (opcional)

Linux e macOS:

```bash
cd ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline
```

Windows (PowerShell ou Git Bash):

```powershell
cd ml
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m src.pipeline
```

Leva menos de um minuto e regenera `data/processed/acoes_rotuladas.csv` e
`ml/artifacts/` (modelo, `metadata.json` e gráficos). Com os dados do repositório, o
modelo, o `metadata.json` e a base rotulada saem idênticos aos versionados; só os
gráficos PNG podem mudar, conforme a versão do matplotlib.

### Usar um extrato novo do Status Invest

1. Exporte o CSV da busca avançada de ações do Status Invest e salve por cima de
   `data/raw/statusinvest-busca-avancada.csv`, com o mesmo nome e as mesmas colunas.
2. Rode o pipeline, como acima, ou pelo próprio Docker, sem instalar o Python. Na pasta
   do projeto (no Windows, use o PowerShell):

   ```bash
   docker run --rm -v "${PWD}:/projeto" -w /projeto/ml python:3.11-slim sh -c "pip install -q -r requirements.txt && python -m src.pipeline"
   ```

3. Reinicie a API para ela carregar o modelo novo: `docker compose restart backend` com
   Docker, ou pare e rode o `uvicorn` de novo sem Docker. O painel não precisa ser
   refeito.

Para voltar aos dados e ao modelo do TCC, rode `git restore data ml/artifacts` e reinicie
a API.

## Reproduzir os experimentos do TCC (opcional)

Na pasta `ml/`, depois de criar o ambiente como em "Treinar de novo". Pode levar uns 20
minutos. As quatro primeiras linhas rodam a validação cruzada aninhada (cinco repetições
de cada grupo de modelos), a quinta faz a consolidação e as análises complementares, e a
última gera as figuras.

Linux e macOS, com o ambiente ativado:

```bash
python -m src.experimentos aninhada_rf_0 aninhada_rf_1 aninhada_rf_2 aninhada_rf_3 aninhada_rf_4
python -m src.experimentos aninhada_svm_0 aninhada_svm_1 aninhada_svm_2 aninhada_svm_3 aninhada_svm_4
python -m src.experimentos aninhada_knn_0 aninhada_knn_1 aninhada_knn_2 aninhada_knn_3 aninhada_knn_4
python -m src.experimentos aninhada_ref_0 aninhada_ref_1 aninhada_ref_2 aninhada_ref_3 aninhada_ref_4
python -m src.experimentos
python -m src.figuras_tcc
```

Windows (PowerShell ou Git Bash):

```powershell
.venv/Scripts/python -m src.experimentos aninhada_rf_0 aninhada_rf_1 aninhada_rf_2 aninhada_rf_3 aninhada_rf_4
.venv/Scripts/python -m src.experimentos aninhada_svm_0 aninhada_svm_1 aninhada_svm_2 aninhada_svm_3 aninhada_svm_4
.venv/Scripts/python -m src.experimentos aninhada_knn_0 aninhada_knn_1 aninhada_knn_2 aninhada_knn_3 aninhada_knn_4
.venv/Scripts/python -m src.experimentos aninhada_ref_0 aninhada_ref_1 aninhada_ref_2 aninhada_ref_3 aninhada_ref_4
.venv/Scripts/python -m src.experimentos
.venv/Scripts/python -m src.figuras_tcc
```

Os resultados ficam em `ml/artifacts/experimentos/`, que já traz as saídas usadas no
trabalho. Os números saem idênticos aos do TCC; mudam só os bytes das figuras e um campo
de controle (`repeticao`) nos arquivos `aninhada_*_r0.json`. Para voltar ao estado do
repositório, rode `git restore ml/artifacts`.

## Testes

A ordem não importa: os testes do `ml` verificam a regra de rotulação, e os do `backend`
usam o modelo que já está no repositório. A partir da raiz do projeto, Linux e macOS:

```bash
cd ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
cd ../backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
```

Windows (PowerShell ou Git Bash):

```powershell
cd ml
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest
cd ../backend
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest
```

Se o ambiente da pasta já existir, pode pular a linha do `venv`.

## Rotas da API

| Método | Rota | Descrição |
|---|---|---|
| GET | `/health` | status do serviço |
| GET | `/modelo` | métricas, importância dos indicadores e matriz de confusão |
| GET | `/acoes?classe=Alto` | ações classificadas (filtro opcional por classe) |
| GET | `/acoes/{ticker}` | classificação de uma ação |
| POST | `/classificar` | classifica a partir dos indicadores informados; campos vazios recebem a mediana |

## Estrutura

```
risco-acoes-b3/
├── data/
│   ├── raw/                     extrato do Status Invest
│   └── processed/               base rotulada (gerada pelo pipeline)
├── ml/
│   ├── config/thresholds.yaml   regra de risco e hiperparâmetros
│   ├── src/
│   │   ├── data/                leitura do CSV
│   │   ├── labeling/            regra de pontuação
│   │   ├── features/            indicadores, imputação e winsorização
│   │   ├── models/              montagem dos modelos e validação cruzada
│   │   ├── evaluation/          matriz de confusão, importância e gráficos
│   │   ├── pipeline.py          treino do modelo servido pela API
│   │   ├── experimentos.py      validação aninhada e análises complementares
│   │   └── figuras_tcc.py       figuras do trabalho
│   ├── tests/
│   └── artifacts/               modelo, metadata, gráficos e experimentos
├── backend/                     API FastAPI
├── frontend/                    painel React (Vite)
└── docker-compose.yml
```
