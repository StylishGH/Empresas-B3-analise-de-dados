# Empresas da B3 (2021–2025)

🇧🇷 Português · [🇺🇸 English](./README.en.md)

[![CI](https://github.com/StylishGH/Empresas-B3-analise-de-dados/actions/workflows/ci.yml/badge.svg)](https://github.com/StylishGH/Empresas-B3-analise-de-dados/actions/workflows/ci.yml)

**Dá para prever, com os balanços de um ano, se o ROE ou o preço da ação de uma empresa sobe no ano seguinte?**

Para o ROE, há algum sinal. Para o preço, não.

[**Abrir o dashboard no Streamlit**](https://ghmendes.streamlit.app)

## Resultados

Validação walk-forward: o modelo treina só com anos anteriores ao ano testado (2023, 2024 e 2025; 122 previsões em transições consecutivas de 1 ano, sem clusters globais nas features).

| Alvo | Acurácia do Random Forest | Referência (classe mais comum no treino) |
| --- | ---: | ---: |
| ROE sobe | **57,4%** (IC 95%: 48,6% a 66,2%) | 51,6% |
| Ação sobe | 37,7% | cerca de 20,5% |

O número da ação é ruim: fica abaixo de um cara ou coroa. A referência é baixa porque a direção do mercado mudou de um ano para o outro.

### Os erros que eu encontrei

1. **Split aleatório (notebook 08):** empresas do mesmo ano caíam no treino e no teste e, como Selic, inflação, Ibovespa e dólar são iguais para todas naquele ano, o modelo aprendia o ano. A acurácia para a ação aparecia acima de 70%. Separando por tempo (walk-forward), caiu para 37,7%.
2. **Vazamento nos clusters (corrigido no `app.py`):** os clusters do K-Means foram calculados sobre médias de 2021–2025 inteiros e entravam como features no classificador, inflando o `ROE_SOBE` de **57,4%** para **62,1%**. Também corrigi duas lacunas de 2 anos (`KLBN11` e `MGLU3`) que o `shift(-1)` tratava como 1 ano. Os clusters ficaram só na aba exploratória.

## O que foi feito

1. Coleta e limpeza de demonstrativos da CVM (lucro líquido e patrimônio líquido) e cálculo do ROE.
2. Cruzamento com cotações anuais do Yahoo Finance.
3. Agrupamento de 46 empresas em 4 clusters com K-Means.
4. Classificação com Random Forest, comparada com uma referência simples.
5. Dashboard em Streamlit e painel no Metabase, com consultas SQL usando CTEs e funções de janela.

![Dashboard no Metabase](metabase/dashboard-b3.png)

As consultas estão em [`metabase/queries_analiticas.sql`](metabase/queries_analiticas.sql).

## Limitações

- Amostra pequena: poucas dezenas de empresas e quatro transições de ano.
- O intervalo de confiança trata as observações como independentes, o que é otimista.
- Ainda não comparei o modelo de ROE com uma regra de reversão à média, que pode explicar parte do resultado.
- Não é recomendação de investimento.

## Como rodar

```bash
git clone https://github.com/StylishGH/Empresas-B3-analise-de-dados.git
cd Empresas-B3-analise-de-dados
pip install -r requirements.txt
python -m streamlit run app.py
```

Python, Pandas, scikit-learn, Plotly, Streamlit, PostgreSQL e Metabase. Licença MIT.
