"""
Application of Markowitz Portfolio Theory -- Week 4 Homework
=============================================================
1. Estimate the covariance matrix of the stock pool
2. Build a minimum variance portfolio (minimize risk, no return target)

Tickers   : MSFT, NVDA, AVGO, BAC, BRO, LMT, ABBV, WMT, CEG, XOM
Benchmark : S&P 500 (^GSPC) -- for reference only
Period    : 2020-01-01 to 2024-12-31
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

# -- Configuration -------------------------------------------------------------

BENCHMARK    = "^GSPC"
STOCKS       = ["MSFT", "NVDA", "AVGO", "BAC", "BRO", "LMT", "ABBV", "WMT", "CEG", "XOM"]
ALL_TICKERS  = [BENCHMARK] + STOCKS
START_DATE   = "2020-01-01"
END_DATE     = "2024-12-31"
TRADING_DAYS = 252
SAVE_DIR     = os.path.expanduser("~/Desktop")


# -- Data Download -------------------------------------------------------------

def download_data(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices and return daily returns."""
    raw     = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    returns = raw.pct_change().dropna()
    return returns


# -- Covariance Matrix ---------------------------------------------------------

def compute_covariance_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the annualised covariance matrix of daily returns.
    Annualised Cov = Daily Cov * 252
    """
    daily_cov = returns.cov()
    ann_cov   = daily_cov * TRADING_DAYS
    return ann_cov


def compute_correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute the correlation matrix (dimensionless, for interpretation)."""
    return returns.corr()


# -- Minimum Variance Portfolio ------------------------------------------------

def min_variance_portfolio(ann_cov: pd.DataFrame) -> dict:
    """
    Solve for the minimum variance portfolio weights.

    Optimization Problem:
        min  w^T * Sigma * w
        s.t. sum(w) = 1
             w_i >= 0   (long-only constraint)

    Parameters
    ----------
    ann_cov : annualised covariance matrix (n x n)

    Returns
    -------
    dict with weights, portfolio variance, portfolio volatility
    """
    n      = len(ann_cov)
    tickers = ann_cov.columns.tolist()

    # Objective: portfolio variance = w^T * Sigma * w
    def portfolio_variance(w):
        return w @ ann_cov.values @ w

    # Gradient (for faster convergence)
    def portfolio_variance_grad(w):
        return 2 * ann_cov.values @ w

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]          # weights sum to 1
    bounds      = [(0.0, 1.0)] * n                                            # long-only
    w0          = np.ones(n) / n                                              # equal-weight start

    result = minimize(
        portfolio_variance,
        w0,
        jac     = portfolio_variance_grad,
        method  = "SLSQP",
        bounds  = bounds,
        constraints = constraints,
        options = {"ftol": 1e-12, "maxiter": 1000},
    )

    if not result.success:
        raise RuntimeError("Optimisation failed: " + result.message)

    weights       = result.x
    port_variance = result.fun
    port_vol      = np.sqrt(port_variance)

    return {
        "weights":    pd.Series(weights, index=tickers),
        "variance":   port_variance,
        "volatility": port_vol,
    }


# -- Portfolio Stats -----------------------------------------------------------

def portfolio_stats(weights: pd.Series, returns: pd.DataFrame, ann_cov: pd.DataFrame) -> dict:
    """Compute annualised return and volatility for a given weight vector."""
    w          = weights.values
    ann_return = (returns[weights.index].mean() * TRADING_DAYS) @ w
    ann_vol    = np.sqrt(w @ ann_cov.values @ w)
    return {"ann_return": ann_return, "ann_vol": ann_vol}


# -- Main ----------------------------------------------------------------------

def main():
    sep = "=" * 75
    print(sep)
    print("  Application of Markowitz Portfolio Theory -- Week 4 Homework")
    print("  Covariance Matrix + Minimum Variance Portfolio")
    print(sep)
    print("  Stocks  : " + ", ".join(STOCKS))
    print("  Period  : " + START_DATE + "  ->  " + END_DATE)
    print(sep)

    # -- Download --------------------------------------------------------------
    print("\n  Downloading data...")
    returns = download_data(ALL_TICKERS, START_DATE, END_DATE)
    stock_returns = returns[STOCKS]
    print("  " + str(len(stock_returns)) + " trading days loaded.\n")

    # -- Covariance Matrix (annualised) ----------------------------------------
    print("  1. Annualised Covariance Matrix (%²)\n")
    ann_cov  = compute_covariance_matrix(stock_returns)
    ann_cov_pct = ann_cov * 10_000   # display as %²
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", lambda x: f"{x:8.4f}")
    print(ann_cov_pct.to_string())

    # -- Correlation Matrix ----------------------------------------------------
    print("\n\n  2. Correlation Matrix\n")
    corr = compute_correlation_matrix(stock_returns)
    pd.set_option("display.float_format", lambda x: f"{x:7.4f}")
    print(corr.to_string())

    # -- Minimum Variance Portfolio --------------------------------------------
    print("\n\n" + sep)
    print("  3. Minimum Variance Portfolio (Long-Only, No Leverage)")
    print(sep)

    mvp    = min_variance_portfolio(ann_cov)
    stats  = portfolio_stats(mvp["weights"], stock_returns, ann_cov)

    print("\n  Optimal Weights:")
    print("  " + "-" * 40)
    for ticker, w in mvp["weights"].items():
        bar  = "█" * int(w * 40)
        print(f"  {ticker:<6}  {w * 100:6.2f}%  {bar}")

    print("\n  Portfolio Metrics (Annualised):")
    print("  " + "-" * 40)
    print(f"  Volatility  : {mvp['volatility'] * 100:.4f}%")
    print(f"  Variance    : {mvp['variance'] * 100:.4f}%")
    print(f"  Exp. Return : {stats['ann_return'] * 100:.4f}%")
    print(sep)

    # -- Equal-Weight Benchmark Comparison -------------------------------------
    n  = len(STOCKS)
    eq_w = pd.Series([1/n]*n, index=STOCKS)
    eq_stats = portfolio_stats(eq_w, stock_returns, ann_cov)

    print("\n  Comparison: Equal-Weight Portfolio vs Min-Variance Portfolio")
    print("  " + "-" * 55)
    print(f"  {'Metric':<22} {'Equal-Weight':>15} {'Min-Variance':>15}")
    print("  " + "-" * 55)
    print(f"  {'Ann. Return (%)':<22} {eq_stats['ann_return']*100:>15.4f} {stats['ann_return']*100:>15.4f}")
    print(f"  {'Ann. Volatility (%)':<22} {eq_stats['ann_vol']*100:>15.4f} {mvp['volatility']*100:>15.4f}")
    vol_reduction = (eq_stats["ann_vol"] - mvp["volatility"]) / eq_stats["ann_vol"] * 100
    print(f"\n  Volatility reduction from optimisation: {vol_reduction:.2f}%")
    print(sep)

    # -- Save Results ----------------------------------------------------------
    # Save covariance matrix
    cov_path  = os.path.join(SAVE_DIR, "week4_covariance_matrix.csv")
    corr_path = os.path.join(SAVE_DIR, "week4_correlation_matrix.csv")
    mvp_path  = os.path.join(SAVE_DIR, "week4_min_variance_portfolio.csv")

    ann_cov.to_csv(cov_path)
    corr.to_csv(corr_path)

    mvp_df = pd.DataFrame({
        "Weight (%)":       mvp["weights"] * 100,
    })
    mvp_df.loc["--- Portfolio ---"] = np.nan
    mvp_df.loc["Ann. Volatility (%)"]  = mvp["volatility"] * 100
    mvp_df.loc["Ann. Variance (%)"]    = mvp["variance"] * 100
    mvp_df.loc["Ann. Exp. Return (%)"] = stats["ann_return"] * 100
    mvp_df.to_csv(mvp_path)

    print(f"\n  Files saved to Desktop:")
    print(f"  -> week4_covariance_matrix.csv")
    print(f"  -> week4_correlation_matrix.csv")
    print(f"  -> week4_min_variance_portfolio.csv")
    print(sep)


if __name__ == "__main__":
    main()