# Application of Markowitz Portfolio Theory

BuildFellowship project applying Markowitz portfolio theory to a 10-stock universe plus the S&P 500.

**Universe:** MSFT, NVDA, AVGO, BAC, BRO, LMT, ABBV, WMT, CEG, XOM  
**Benchmark:** S&P 500 (`^GSPC`)  
**Sample:** 2020-01-01 to 2024-12-31

## What's in this repo

Weekly Python analyses covering:

- CAPM regressions and betas
- Covariance estimation and the minimum-variance portfolio
- Efficient frontier construction
- Rebalancing with transaction costs
- Active portfolio construction
- PCA factor comparison

Write-up: `Application of Markowitz Portfolio Theory.pdf`

## Setup

```bash
pip install numpy pandas yfinance scipy
```
