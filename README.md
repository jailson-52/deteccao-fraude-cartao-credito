# Detecção de Anomalias e Fraudes em Transações de Cartão de Crédito

Projeto desenvolvido em Python como parte do desafio **Detecção de Anomalias em Transações** da DIO. O objetivo é construir um pipeline completo de Machine Learning — da exploração dos dados à explicabilidade do modelo — para identificar transações fraudulentas em um cenário altamente desbalanceado.

## 📌 O Problema e o Desafio do Desbalanceamento

A base de dados utilizada contém transações reais de cartão de crédito, onde:
* **99,83%** das transações são legítimas (`Class = 0`);
* Apenas **0,17%** são fraudes (`Class = 1`).

Em cenários assim, a **acurácia engana**: um modelo "cego" que apenas responde *não é fraude* para todas as transações atingiria mais de 99% de acurácia, mas falharia completamente no objetivo de negócio. Por isso, a avaliação foi direcionada para a classe de fraude, utilizando:
* **Recall:** dos casos reais de fraude, quantos o modelo conseguiu capturar?
* **Precisão:** das transações marcadas como fraude, quantas realmente eram fraude?
* **F1-Score e Curva Precision-Recall (PR-AUC):** equilíbrio entre precisão e recall, sendo a PR-AUC a métrica mais informativa para dados desbalanceados.

## 🛠️ Preparação dos Dados

O dataset é carregado diretamente via URL (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), sem necessidade de versionar o arquivo localmente no repositório.

As principais etapas de pré-processamento foram:
1. **Transformação Logarítmica:** aplicação de `np.log1p` na variável `Amount` para suavizar a assimetria e reduzir o impacto de *outliers* de valor.
2. **Divisão Estratificada:** uso de `train_test_split` com `stratify=y` para garantir que a mesma proporção de 0,17% de fraudes fosse preservada nos conjuntos de treino e teste.
3. **Padronização sem *Data Leakage*:** o `StandardScaler` foi ajustado apenas nos dados de treino (e encapsulado dentro de um `Pipeline` na etapa de otimização), evitando vazamento de informações do conjunto de teste.

## 📊 Comparação entre Modelos (Classe de Fraude)

Foram treinados e comparados três modelos principais:
* **Regressão Logística** (baseline);
* **Random Forest** (com `class_weight='balanced'`);
* **XGBoost** (com ajuste de `scale_pos_weight`).

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1-Score (Fraude) |
| :--- | :---: | :---: | :---: |
| Regressão Logística (Baseline) | *[preencher]* | *[preencher]* | *[preencher]* |
| Random Forest (`balanced`) | *[preencher]* | *[preencher]* | *[preencher]* |
| XGBoost (Inicial) | 0.87 | 0.83 | *[preencher]* |
| XGBoost (GridSearchCV - Limiar 0.5) | 0.22 | 0.89 | *[preencher]* |
| **XGBoost (GridSearchCV - Limiar 0.3)** | **0.13** | **0.90** | *[preencher]* |

*(A tabela acima já traz os valores do XGBoost que você obteve; basta preencher as linhas de Regressão Logística, Random Forest e o F1.)*

## 🎯 Limiar de Decisão e Explicabilidade (SHAP)

* **Limiar de Decisão (`0.3`):** Ao reduzir o threshold padrão de `0.5` para `0.3` no modelo otimizado via `GridSearchCV` (`scoring='recall'`), o Recall subiu para **0.90**, priorizando capturar o máximo possível de fraudes reais (em detrimento de um aumento nos falsos positivos, que exige revisão ou bloqueio preventivo).
* **SHAP (Explicabilidade):** Foi utilizado o `TreeExplainer` sobre o modelo campeão extraído do `Pipeline` para gerar o gráfico de resumo (`summary_plot`), identificando quais componentes transformados por PCA (`V1` a `V28`) e variáveis financeiras mais influenciaram cada transação a ser classificada como fraude.

## 🔄 O que mudou em relação à abordagem base da Expert

* Encapsulamento completo do `StandardScaler` e do `XGBClassifier` dentro de um `Pipeline` antes do `GridSearchCV`, garantindo rigor contra *data leakage*.
* Uso de `tree_method='hist'` no XGBoost para acelerar o treinamento em CPU.
* Tratamento explícito de compatibilidade nas versões mais recentes do `seaborn` (`hue='Class'`) e do `shap` (`shap_values`) para renderização limpa de todos os gráficos e tabelas.

## 🚀 Como Executar

1. Abra o notebook (`.ipynb`) presente neste repositório no **Google Colab** ou Jupyter Notebook.
2. Execute todas as células em ordem — os dados serão baixados automaticamente da URL pública.
3. Todas as saídas (tabelas, métricas, curvas ROC/PR e gráficos SHAP) já estão salvas no notebook para visualização rápida.
