"""
Application of Markowitz Portfolio Theory -- Week 3 Homework
=============================================================
CAPM Regression for S&P 500 + 10 stocks

Steps:
  1. Collect stock + S&P 500 data
  2. Calculate excess returns (return - risk-free rate)
  3. Regress excess stock return on excess S&P 500 return

Tickers   : ^GSPC, MSFT, NVDA, AVGO, BAC, BRO, LMT, ABBV, WMT, CEG, XOM
Period    : 2020-01-01 to 2024-12-31
Risk-Free : 5% p.a. (annualised), converted to daily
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
RISK_FREE_RATE = 0.05                    # annualised risk-free rate (5%)
TRADING_DAYS   = 252
DAILY_RF       = RISK_FREE_RATE / TRADING_DAYS   # daily risk-free rate
SAVE_PATH      = os.path.expanduser("~/Desktop/capm_results.csv")


# -- Step 1: Download Data -----------------------------------------------------

def download_data(tickers: list, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Download adjusted closing prices for all 11 tickers
    and return a DataFrame of daily returns.
    """
    raw = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)["Close"]
    returns = raw.pct_change().dropna()
    return returns


# -- Step 2: Calculate Excess Returns ------------------------------------------

def compute_excess_returns(returns: pd.DataFrame, daily_rf: float) -> pd.DataFrame:
    """
    Calculate excess returns for all tickers.
    Excess Return = Daily Return - Daily Risk-Free Rate
    """
    excess = returns - daily_rf
    return excess


# -- Step 3: CAPM Regression ---------------------------------------------------

def run_capm_regression(
    stock_excess: pd.Series,
    market_excess: pd.Series,
    start_date: str,
    end_date: str,
) -> dict:
    """
    Regress excess stock return on excess market return.

    Model: R_i - R_f = alpha + beta * (R_m - R_f) + epsilon

    Parameters
    ----------
    stock_excess  : excess return series for the stock
    market_excess : excess return series for the market (S&P 500)
    start_date    : period start (YYYY-MM-DD)
    end_date      : period end   (YYYY-MM-DD)

    Returns
    -------
    dict with alpha, beta, r_squared, p_value_alpha, p_value_beta, std_err_beta
    """
    y = stock_excess.loc[start_date:end_date]   # dependent variable
    x = market_excess.loc[start_date:end_date]  # independent variable

    # OLS regression using scipy
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

    return {
        "Alpha (daily)":    round(intercept, 6),
        "Alpha (ann %)":    round(intercept * TRADING_DAYS * 100, 4),
        "Beta":             round(slope, 4),
        "R-Squared":        round(r_value ** 2, 4),
        "P-Value (Beta)":   round(p_value, 4),
        "Std Err (Beta)":   round(std_err, 4),
    }


# -- Interpretation Helper -----------------------------------------------------

def interpret(ticker: str, alpha_ann: float, beta: float, r2: float, p_value: float) -> str:
    """Generate a plain English interpretation of the CAPM results."""
    lines = []

    # Beta interpretation
    if beta > 1.2:
        lines.append("High beta -- moves more aggressively than the market.")
    elif beta > 0.8:
        lines.append("Beta near 1 -- moves broadly in line with the market.")
    elif beta > 0:
        lines.append("Low beta -- more defensive, less sensitive to market swings.")
    else:
        lines.append("Negative beta -- tends to move opposite to the market.")

    # Alpha interpretation
    if alpha_ann > 0:
        lines.append("Positive alpha -- outperformed market after adjusting for risk.")
    else:
        lines.append("Negative alpha -- underperformed market after adjusting for risk.")

    # Statistical significance
    if p_value < 0.05:
        lines.append("Beta is statistically significant (p < 0.05).")
    else:
        lines.append("Beta is NOT statistically significant (p >= 0.05).")

    return " | ".join(lines)


# -- Main ----------------------------------------------------------------------

def main():
    sep = "=" * 75
    print(sep)
    print("  Application of Markowitz Portfolio Theory -- Week 3 Homework")
    print("  CAPM Regression")
    print(sep)
    print("  Tickers    : " + ", ".join(ALL_TICKERS))
    print("  Period     : " + START_DATE + "  ->  " + END_DATE)
    print("  Risk-Free  : " + str(int(RISK_FREE_RATE * 100)) + "% p.a.  |  Daily RF: " + str(round(DAILY_RF * 100, 6)) + "%")
    print(sep)

    # -- Step 1: Download data -------------------------------------------------
    print("\n  Step 1: Downloading data for all 11 tickers...")
    returns = download_data(ALL_TICKERS, START_DATE, END_DATE)
    print("  " + str(len(returns)) + " trading days loaded")
    print("  Tickers: " + ", ".join(returns.columns.tolist()) + "\n")

    # -- Step 2: Calculate excess returns --------------------------------------
    print("  Step 2: Calculating excess returns (return - risk-free rate)...")
    excess_returns = compute_excess_returns(returns, DAILY_RF)
    market_excess  = excess_returns[BENCHMARK]
    print("  Excess returns calculated for all 11 tickers.\n")

    # -- Step 3: Run CAPM regression for all tickers ---------------------------
    print("  Step 3: Running CAPM regression for all 11 tickers...")
    print(sep)

    results = {}
    for ticker in ALL_TICKERS:
        reg = run_capm_regression(
            excess_returns[ticker],
            market_excess,
            START_DATE,
            END_DATE,
        )
        results[ticker] = reg

        # Print per-stock summary
        print("\n  " + ticker)
        print("  " + "-" * 40)
        for k, v in reg.items():
            print("  " + k.ljust(20) + ": " + str(v))
        print("  " + interpret(
            ticker,
            reg["Alpha (ann %)"],
            reg["Beta"],
            reg["R-Squared"],
            reg["P-Value (Beta)"],
        ))

    # -- Summary Table ---------------------------------------------------------
    print("\n" + sep)
    print("  CAPM Regression Summary -- All 11 Tickers")
    print(sep)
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
        print("\n  ERROR: Permission denied. Run in Terminal: chmod 755 ~/Desktop")
    except Exception as e:
        print("\n  ERROR: " + str(e))
    print(sep)


if __name__ == "__main__":
    main()