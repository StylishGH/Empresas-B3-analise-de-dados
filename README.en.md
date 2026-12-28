# B3 Listed Companies (2021–2025)

[🇧🇷 Português](./README.md) · 🇺🇸 English

[![CI](https://github.com/StylishGH/Empresas-B3-analise-de-dados/actions/workflows/ci.yml/badge.svg)](https://github.com/StylishGH/Empresas-B3-analise-de-dados/actions/workflows/ci.yml)

**Can one year of financial statements predict whether a company's ROE or stock price will rise the next year?**

For ROE there is some signal. For price there is not.

[**Open the Streamlit dashboard**](https://ghmendes.streamlit.app)

## Results

Walk-forward validation: the model trains only on years before the tested one (2023, 2024 and 2025; 122 predictions across consecutive 1-year transitions, with no global clusters in the features).

| Target | Random Forest accuracy | Baseline (most common class in training) |
| --- | ---: | ---: |
| ROE rises | **57.4%** (95% CI: 48.6% to 66.2%) | 51.6% |
| Stock rises | 37.7% | about 20.5% |

The stock result is poor: below a coin flip. The baseline is low because market direction flipped from one year to the next.

### The mistakes I found

1. **Random split (notebook 08):** companies from the same year landed on both sides and, since interest rate, inflation, Ibovespa and exchange rate are identical for all of them in a given year, the model learned the year. Stock accuracy showed above 70%. With a time-based split (walk-forward), it dropped to 37.7%.
2. **Cluster leakage (fixed in `app.py`):** K-Means clusters were computed over full 2021–2025 averages and fed into the classifier as features, inflating `ROE_SOBE` from **57.4%** to **62.1%**. I also filtered out two 2-year gaps (`KLBN11` and `MGLU3`) that `shift(-1)` had treated as 1-year transitions. Clusters are now kept strictly in the exploratory tab.

## What was done

1. Collected and cleaned CVM filings (net income and equity) and computed ROE.
2. Joined them with yearly prices from Yahoo Finance.
3. Grouped 46 companies into 4 clusters with K-Means.
4. Classified with Random Forest, compared against a simple baseline.
5. Built a Streamlit dashboard and a Metabase panel, with SQL queries using CTEs and window functions.

![Metabase dashboard](metabase/dashboard-b3.png)

Queries are in [`metabase/queries_analiticas.sql`](metabase/queries_analiticas.sql).

## Limitations

- Small sample: a few dozen companies and four year transitions.
- The confidence interval treats observations as independent, which is optimistic.
- The ROE model has not yet been compared with a mean-reversion rule, which may explain part of the result.
- Not investment advice.

## Running it

```bash
git clone https://github.com/StylishGH/Empresas-B3-analise-de-dados.git
cd Empresas-B3-analise-de-dados
pip install -r requirements.txt
python -m streamlit run app.py
```

Python, Pandas, scikit-learn, Plotly, Streamlit, PostgreSQL and Metabase. MIT License.
