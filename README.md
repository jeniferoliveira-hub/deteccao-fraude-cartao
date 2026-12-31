# Detecção de fraude em cartão de crédito

Desafio de Projeto DIO / Santander Open Academy. O código, as tabelas e as curvas estão em [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb).

## O problema

São 284.807 transações, das quais 492 são fraudes (0,17%). Responder sempre "não é fraude" dá 99,83% de acurácia e recall zero. Por isso a avaliação usa, na classe de fraude:

- **Recall:** quantas fraudes reais foram encontradas.
- **Precisão:** quantos alertas eram fraude de verdade.
- **F1:** equilíbrio entre as duas.
- **PR-AUC:** resumo da curva precisão-recall.

## Preparação dos dados

- Remoção de 1.081 linhas duplicadas antes da separação.
- `np.log1p` no valor.
- Variáveis de tempo: hora (em ciclo de 24h desde a primeira transação), segundos desde a transação anterior e quantidade nos últimos 60 segundos. A base não identifica o cartão, então elas medem o movimento geral.
- Separação 80/20 com `stratify` (95 fraudes no teste).
- `StandardScaler` dentro do `Pipeline`, para o teste não influenciar a padronização.

## Comparação dos modelos (teste, limiar 0,5, classe de fraude)

| Modelo | Recall | Precisão | F1 | PR-AUC |
|---|---|---|---|---|
| Regressão logística | 0,874 | 0,053 | 0,100 | 0,676 |
| Random Forest | 0,789 | 0,735 | 0,761 | 0,788 |
| XGBoost | 0,811 | 0,733 | 0,770 | 0,791 |

A regressão logística tem o maior recall, mas cerca de 19 em cada 20 alertas dela são falsos.

## Peso, undersampling e oversampling (validação cruzada no treino)

| Estratégia | Recall | Precisão | F1 |
|---|---|---|---|
| Logística + peso | 0,907 | 0,054 | 0,102 |
| Logística + undersampling | 0,905 | 0,044 | 0,083 |
| Logística + oversampling | 0,905 | 0,054 | 0,102 |
| XGBoost + peso | 0,833 | 0,825 | 0,829 |
| XGBoost + undersampling | 0,918 | 0,038 | 0,072 |
| XGBoost + oversampling | 0,823 | 0,823 | 0,823 |

No XGBoost, o undersampling aumentou o recall, mas a precisão desabou.

## Busca de hiperparâmetros

O `GridSearchCV` com `refit="recall"` escolheu, para Random Forest e XGBoost, configurações simples com recall maior e precisão muito baixa (no teste, 0,246 e 0,073 no limiar 0,5). Otimizar uma métrica sozinha cobra caro na outra.

## Limiar de decisão

Critério, aplicado só na validação: maior recall entre as combinações com precisão de pelo menos 50%. Os modelos sem busca foram incluídos entre os candidatos depois que, na primeira execução, nenhum modelo ajustado passou no critério.

**Escolha: Random Forest com limiar 0,3.**

| Teste | Fraudes encontradas | Alarmes falsos | Recall | Precisão | F1 |
|---|---|---|---|---|---|
| Limiar 0,5 | 75 de 95 | 27 | 0,789 | 0,735 | 0,761 |
| Limiar 0,3 | 79 de 95 | 117 | 0,832 | 0,403 | 0,543 |

Limitações:

- A precisão caiu de 0,551 na validação para 0,403 no teste, abaixo do mínimo definido.
- O XGBoost com limiar 0,3 teve no teste recall 0,821 e precisão 0,574, um equilíbrio que pode ser preferível. A escolha não foi trocada para o teste não virar critério de seleção.
- Treinando no passado (80% do tempo) e medindo no futuro, o modelo escolhido teve recall 0,824 e precisão 0,421, com 74 fraudes no período.

## O que o SHAP mostrou

As variáveis que mais pesaram foram V14, V12, V4, V10, V3 e V11. Valores baixos de V14, V12, V10 e V3 e valores altos de V4 e V11 empurram a previsão para fraude. O gráfico em cascata detalha uma transação de fraude real, de valor 1,00, com V14, V10 e V12 como principais fatores.

As variáveis V são componentes de PCA, sem significado de negócio conhecido. As variáveis de tempo criadas não apareceram entre as 15 de maior peso no SHAP.

## O que mudei em relação ao roteiro

- Removi duplicatas.
- Coloquei a padronização dentro do Pipeline.
- Escolhi modelo e limiar por validação cruzada, não pelo teste.
- Comparei peso, undersampling e oversampling.
- Levei o Random Forest ao ajuste de limiar.
- Criei variáveis de tempo e fiz uma avaliação temporal.

## Como rodar

Abra o notebook no Google Colab e use **Executar tudo**. A base é lida pelo [link oficial](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) e não fica no repositório. Fora do Colab: `pip install -r requirements.txt`.

## Projeto desenvolvido com apoio de IA(Claude) no código e algumas alterações no texto, para melhor compreensão.
