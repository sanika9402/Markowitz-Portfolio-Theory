# Application of Markowitz Portfolio Theory

BuildFellowship project applying Markowitz portfolio theory to a 10-stock universe plus the S&P 500.

**Universe:** MSFT, NVDA, AVGO, BAC, BRO, LMT, ABBV, WMT, CEG, XOM  
**Benchmark:** S&P 500 (`^GSPC`)  
**Sample:** 2020-01-01 to 2024-12-31

## Code (in order)

| # | File | Topic |
|---|------|--------|
| 01 | `code/01_week2_risk_measures.py` | Risk metrics (vol, drawdown, Sharpe, VaR/CVaR) |
| 02 | `code/02_week3_capm.py` | CAPM regressions and betas |
| 03 | `code/03_week4_min_variance.py` | Covariance matrix + minimum-variance portfolio |
| 04 | `code/04_week5_efficient_frontier.py` | Markowitz efficient frontier + cash |
| 05 | `code/05_week6_transaction_costs.py` | Rebalancing with transaction costs |
| 06 | `code/06_week7_active_portfolio.py` | Active portfolio / tracking error |
| 07 | `code/07_week8_pca_factors.py` | PCA factor covariance models |
| 08 | `code/08_generate_pdf_report.py` | PDF report generator |
| 09 | `code/09_project_analysis.py` | Full project analysis (sectors, VaR/ES, frontier, diversification) |

Drafts live in `drafts/`. Outputs are in `results/`. Slides are in `slides/`. Write-up is in `writeup/`.

## Setup

```bash
pip install numpy pandas yfinance scipy scikit-learn matplotlib fpdf
```
