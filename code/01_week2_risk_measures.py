"""
Application of Markowitz Portfolio Theory -- Week 2 Homework
=============================================================
Downloads: S&P 500 (^GSPC) + 10 stocks via yfinance (11 total)
Risk Measures: Avg Daily Return, Volatility, Max Drawdown,
               Tracking Error, Sharpe Ratio, VaR, CVaR

Tickers   : ^GSPC, MSFT, NVDA, AVGO, BAC, BRO, LMT, ABBV, WMT, CEG, XOM
Benchmark : S&P 500 (^GSPC) -- also used for Tracking Error calculation
Confidence: 95%
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats

# -- Configuration -------------------------------------------------------------

BENCHMARK      = "^GSPC"
STOCKS         = ["MSFT", "NVDA", "AVGO", "BAC", "BRO", "LMT", "ABBV", "WMT", "CEG", "XOM"]
ALL_TICKERS    = [BENCHMARK] + STOCKS    # S&P 500 + 10 stocks = 11 total
START_DATE     = "2020-01-01"
END_DATE       = "2024-12-31"
CONFIDENCE     = 0.95
RISK_FREE_RATE = 0.05
TRADING_DAYS   = 252
SAVE_PATH      = os.path.expanduser("~/Desktop/risk_results.csv")


# -- Data Download -------------------------------------------------------------

def download_data(tickers: list, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Download adjusted closing prices for all 11 tickers (S&P 500 + 10 stocks)
    and return a DataFrame of daily returns.
    """
    raw = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)["Close"]
    returns = raw.pct_change().dropna()
    return returns


# -- 1. Average Daily Return ---------------------------------------------------

def compute_avg_daily_return(returns: pd.Series, start_date: str, end_date: str) -> float:
    """Calculate the mean daily return over the specified period."""
    period = returns.loc[start_date:end_date]
    return period.mean()


# -- 2. Daily Volatility -------------------------------------------------------

def compute_daily_volatility(returns: pd.Series, start_date: str, end_date: str) -> float:
    """Measure the standard deviation of daily returns over the specified period."""
    period = returns.loc[start_date:end_date]
    return period.std()


# -- 3. Maximum Drawdown (O(N)) ------------------------------------------------

def compute_max_drawdown(returns: pd.Series, start_date: str, end_date: str) -> float:
    """
    Determine the maximum drawdown over the specified period.
    O(N) single-pass: track running peak, compute drawdown at each step.
    Returns a negative number e.g. -0.34 means -34% drawdown.
    """
    period     = returns.loc[start_date:end_date]
    cumulative = (1 + period).cumprod()
    peak       = cumulative.iloc[0]
    max_dd     = 0.0

    for value in cumulative:
        if value > peak:
            peak = value
        drawdown = (peak - value) / peak
        if drawdown > max_dd:
            max_dd = drawdown

    return -max_dd


# -- 4. Tracking Error ---------------------------------------------------------

def compute_tracking_error(
    stock_returns: pd.Series,
    benchmark_returns: pd.Series,
    start_date: str,
    end_date: str,
) -> float:
    """
    Calculate annualised tracking error of a ticker relative to the S&P 500.
    Tracking Error = std(ticker_return - benchmark_return) * sqrt(252)
    """
    stock  = stock_returns.loc[start_date:end_date]
    bench  = benchmark_returns.loc[start_date:end_date]
    active = stock - bench
    return active.std() * np.sqrt(TRADING_DAYS)


# -- 5. Sharpe Ratio -----------------------------------------------------------

def compute_sharpe_ratio(returns: pd.Series, start_date: str, end_date: str) -> float:
    """
    Calculate the annualised Sharpe Ratio.
    Sharpe = (avg_daily_return - daily_rf) / daily_vol * sqrt(252)
    """
    period     = returns.loc[start_date:end_date]
    avg_return = period.mean()
    volatility = period.std()
    daily_rf   = RISK_FREE_RATE / TRADING_DAYS
    return (avg_return - daily_rf) / volatility * np.sqrt(TRADING_DAYS)


# -- 6. Value at Risk (VaR) ----------------------------------------------------

def compute_var(
    returns: pd.Series,
    start_date: str,
    end_date: str,
    confidence: float = CONFIDENCE,
) -> float:
    """
    Calculate VaR assuming returns follow a normal distribution.
    Mean = avg daily return, Std = daily volatility (per assignment).
    Returns a positive number representing the loss threshold.
    """
    period = returns.loc[start_date:end_date]
    mu     = period.mean()
    sigma  = period.std()
    var    = stats.norm.ppf(1 - confidence, loc=mu, scale=sigma)
    return -var


# -- 7. Conditional VaR / Expected Shortfall -----------------------------------

def compute_cvar(
    returns: pd.Series,
    start_date: str,
    end_date: str,
    confidence: float = CONFIDENCE,
) -> float:
    """
    Calculate CVaR assuming returns follow a normal distribution.
    Mean = avg daily return, Std = daily volatility (per assignment).
    Formula: CVaR = -(mu - sigma * phi(z) / alpha)
    Returns a positive number representing the expected tail loss.
    """
    period = returns.loc[start_date:end_date]
    mu     = period.mean()
    sigma  = period.std()
    alpha  = 1 - confidence
    z      = stats.norm.ppf(alpha)
    cvar   = mu - sigma * stats.norm.pdf(z) / alpha
    return -cvar


# -- Main ----------------------------------------------------------------------

def main():
    sep = "=" * 75
    print(sep)
    print("  Application of Markowitz Portfolio Theory -- Week 2 Homework")
    print(sep)
    print("  Total tickers : " + str(len(ALL_TICKERS)) + " (S&P 500 + 10 stocks)")
    print("  All tickers   : " + ", ".join(ALL_TICKERS))
    print("  Period        : " + START_DATE + "  ->  " + END_DATE)
    print("  Confidence    : " + str(int(CONFIDENCE * 100)) + "%")
    print("  Risk-Free     : " + str(int(RISK_FREE_RATE * 100)) + "% p.a.")
    print(sep)

    # -- Download all 11 tickers -----------------------------------------------
    print("\n  Downloading all 11 tickers from Yahoo Finance...")
    returns           = download_data(ALL_TICKERS, START_DATE, END_DATE)
    benchmark_returns = returns[BENCHMARK]
    print("  " + str(len(returns)) + " trading days loaded")
    print("  Tickers downloaded: " + ", ".join(returns.columns.tolist()) + "\n")

    # -- Compute all 7 metrics for all 11 tickers ------------------------------
    results = {}
    for ticker in ALL_TICKERS:
        r = returns[ticker]
        results[ticker] = {
            "Avg Daily Ret (%)":   round(compute_avg_daily_return(r, START_DATE, END_DATE) * 100, 4),
            "Daily Vol (%)":       round(compute_daily_volatility(r, START_DATE, END_DATE) * 100, 4),
            "Max Drawdown (%)":    round(compute_max_drawdown(r, START_DATE, END_DATE) * 100, 4),
            "Tracking Err (ann%)": round(compute_tracking_error(r, benchmark_returns, START_DATE, END_DATE) * 100, 4),
            "Sharpe Ratio":        round(compute_sharpe_ratio(r, START_DATE, END_DATE), 4),
            "VaR 95% (%)":         round(compute_var(r, START_DATE, END_DATE) * 100, 4),
            "CVaR 95% (%)":        round(compute_cvar(r, START_DATE, END_DATE) * 100, 4),
        }

    df = pd.DataFrame(results).T
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", 10)
    print(df.to_string())
    print(sep)

    # -- Save CSV to Desktop ---------------------------------------------------
    try:
        df.to_csv(SAVE_PATH)
        if os.path.exists(SAVE_PATH):
            print("\n  Results saved to : " + SAVE_PATH)
            print("  File size        : " + str(os.path.getsize(SAVE_PATH)) + " bytes")
        else:
            raise FileNotFoundError("File not found after saving.")
    except PermissionError:
        print("\n  ERROR: Permission denied. Run this in Terminal: chmod 755 ~/Desktop")
    except Exception as e:
        print("\n  ERROR: " + str(e))
    print(sep)


if __name__ == "__main__":
    main()