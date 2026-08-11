"""
Application of Markowitz Portfolio Theory -- Week 6 Homework
=============================================================
Add transaction costs to the Markowitz portfolio model.

Homework requirements from Week 6:
1. Add a transaction cost term to the Markowitz portfolio objective
2. Use either zero initial position or a random initial position
3. Use transaction cost coefficient = 2 bps of trade size in USD
4. Multiply risk/return terms by holding period so all objective terms are in USD

Model used:
    max  H * (mu^T x)  -  (lam / 2) * H * (x^T Sigma x)  -  c * sum(|x - x0|)

where:
    x   = target holdings in USD
    x0  = initial holdings in USD
    H   = holding period in trading days
    c   = transaction cost rate = 0.0002
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

# -- Configuration -------------------------------------------------------------

STOCKS                 = ["MSFT", "NVDA", "AVGO", "BAC", "BRO", "LMT", "ABBV", "WMT", "CEG", "XOM"]
START_DATE             = "2020-01-01"
END_DATE               = "2024-12-31"
TRADING_DAYS           = 252
SAVE_DIR               = os.path.expanduser("~/Desktop")

PORTFOLIO_VALUE_USD    = 1_000_000
HOLDING_PERIOD_DAYS    = 21
RISK_AVERSION          = 5.0
TCOST_BPS              = 2
TCOST_RATE             = TCOST_BPS / 10_000   # 0.0002

USE_RANDOM_INITIAL_POS = True   # change to False for zero initial position
RANDOM_SEED            = 42


# -- Data Download -------------------------------------------------------------

def download_data(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices and return daily returns."""
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    returns = raw.pct_change().dropna()
    return returns


# -- Initial Position ----------------------------------------------------------

def build_initial_weights(tickers: list, use_random: bool = True, seed: int = 42) -> pd.Series:
    """
    Build initial weights.
    If use_random=False, returns zero vector.
    If use_random=True, returns random long-only weights summing to 1.
    """
    n = len(tickers)

    if use_random:
        rng = np.random.default_rng(seed)
        raw = rng.random(n)
        w0 = raw / raw.sum()
    else:
        w0 = np.zeros(n)

    return pd.Series(w0, index=tickers)


# -- With Transaction Cost -----------------------------------------------------

def solve_markowitz_with_transaction_cost(
    daily_returns: pd.DataFrame,
    initial_weights: pd.Series,
    portfolio_value_usd: float,
    holding_period_days: int,
    risk_aversion: float,
    tcost_rate: float,
) -> dict:
    """
    Solve:
        max  H*(mu^T x) - (lam/2)*H*(x^T Sigma x) - c*sum(|x-x0|)
    subject to:
        sum(w)=1, w_i>=0
    where x = V*w
    """
    tickers = daily_returns.columns.tolist()
    n = len(tickers)

    mu_daily = daily_returns.mean().values
    Sigma_daily = daily_returns.cov().values

    w0 = initial_weights.loc[tickers].values
    x0 = portfolio_value_usd * w0

    def objective(w):
        x = portfolio_value_usd * w
        exp_pnl_usd = holding_period_days * (mu_daily @ x)
        risk_usd = holding_period_days * (x @ Sigma_daily @ x)
        tcost_usd = tcost_rate * np.sum(np.abs(x - x0))
        utility_usd = exp_pnl_usd - (risk_aversion / 2.0) * risk_usd - tcost_usd
        return -utility_usd

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0.0, 1.0)] * n

    if np.sum(w0) > 0:
        w_start = w0.copy()
    else:
        w_start = np.ones(n) / n

    result = minimize(
        objective,
        w_start,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 3000},
    )

    if not result.success:
        raise RuntimeError("Optimisation failed: " + result.message)

    w_opt = result.x
    x_opt = portfolio_value_usd * w_opt

    exp_pnl_usd = holding_period_days * (mu_daily @ x_opt)
    risk_usd = holding_period_days * (x_opt @ Sigma_daily @ x_opt)
    tcost_usd = tcost_rate * np.sum(np.abs(x_opt - x0))
    utility_usd = exp_pnl_usd - (risk_aversion / 2.0) * risk_usd - tcost_usd

    turnover_usd = np.sum(np.abs(x_opt - x0))
    turnover_pct = turnover_usd / portfolio_value_usd

    ann_return = (daily_returns.mean().values @ w_opt) * TRADING_DAYS
    ann_vol = np.sqrt(w_opt @ (daily_returns.cov().values * TRADING_DAYS) @ w_opt)

    return {
        "weights": pd.Series(w_opt, index=tickers),
        "initial_weights": pd.Series(w0, index=tickers),
        "target_usd": pd.Series(x_opt, index=tickers),
        "initial_usd": pd.Series(x0, index=tickers),
        "trade_usd": pd.Series(x_opt - x0, index=tickers),
        "turnover_usd": turnover_usd,
        "turnover_pct": turnover_pct,
        "exp_pnl_usd": exp_pnl_usd,
        "risk_penalty_usd": (risk_aversion / 2.0) * risk_usd,
        "tcost_usd": tcost_usd,
        "utility_usd": utility_usd,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
    }


# -- Without Transaction Cost --------------------------------------------------

def solve_markowitz_without_transaction_cost(
    daily_returns: pd.DataFrame,
    portfolio_value_usd: float,
    holding_period_days: int,
    risk_aversion: float,
) -> dict:
    """
    Comparison case without transaction cost.
    """
    tickers = daily_returns.columns.tolist()
    n = len(tickers)

    mu_daily = daily_returns.mean().values
    Sigma_daily = daily_returns.cov().values

    def objective(w):
        x = portfolio_value_usd * w
        exp_pnl_usd = holding_period_days * (mu_daily @ x)
        risk_usd = holding_period_days * (x @ Sigma_daily @ x)
        utility_usd = exp_pnl_usd - (risk_aversion / 2.0) * risk_usd
        return -utility_usd

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds = [(0.0, 1.0)] * n
    w0 = np.ones(n) / n

    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 3000},
    )

    if not result.success:
        raise RuntimeError("Optimisation failed (no-cost case): " + result.message)

    w_opt = result.x
    ann_return = (daily_returns.mean().values @ w_opt) * TRADING_DAYS
    ann_vol = np.sqrt(w_opt @ (daily_returns.cov().values * TRADING_DAYS) @ w_opt)

    return {
        "weights": pd.Series(w_opt, index=tickers),
        "ann_return": ann_return,
        "ann_vol": ann_vol,
    }


# -- Printing Helpers ----------------------------------------------------------

def print_weight_table(title: str, weights: pd.Series):
    print("\n" + title)
    print("  " + "-" * 55)
    for ticker, w in weights.sort_values(ascending=False).items():
        bar = "█" * int(w * 40)
        print(f"  {ticker:<6} {w*100:8.2f}%  {bar}")


def print_trade_table(initial_usd: pd.Series, target_usd: pd.Series, trade_usd: pd.Series):
    print("\n  Rebalancing Trades")
    print("  " + "-" * 78)
    print(f"  {'Ticker':<8}{'Initial USD':>16}{'Target USD':>16}{'Trade USD':>16}{'Action':>12}")
    print("  " + "-" * 78)

    for ticker in initial_usd.index:
        trade = trade_usd[ticker]
        action = "BUY" if trade > 1e-8 else ("SELL" if trade < -1e-8 else "HOLD")
        print(f"  {ticker:<8}{initial_usd[ticker]:>16,.2f}{target_usd[ticker]:>16,.2f}{trade:>16,.2f}{action:>12}")


# -- Main ----------------------------------------------------------------------

def main():
    sep = "=" * 88
    print(sep)
    print("  Application of Markowitz Portfolio Theory -- Week 6 Homework")
    print("  Markowitz Portfolio with Transaction Costs")
    print(sep)
    print("  Stocks              : " + ", ".join(STOCKS))
    print("  Period              : " + START_DATE + "  ->  " + END_DATE)
    print(f"  Portfolio Value     : ${PORTFOLIO_VALUE_USD:,.0f}")
    print(f"  Holding Period      : {HOLDING_PERIOD_DAYS} trading days")
    print(f"  Risk Aversion (λ)   : {RISK_AVERSION}")
    print(f"  Transaction Cost    : {TCOST_BPS} bps = {TCOST_RATE:.4%} of trade size")
    print(f"  Initial Position    : {'Random vector' if USE_RANDOM_INITIAL_POS else 'Zero vector'}")
    print(sep)

    print("\n  Downloading data...")
    returns = download_data(STOCKS, START_DATE, END_DATE)
    print(f"  {len(returns)} trading days loaded.")

    init_w = build_initial_weights(
        tickers=STOCKS,
        use_random=USE_RANDOM_INITIAL_POS,
        seed=RANDOM_SEED,
    )

    no_cost = solve_markowitz_without_transaction_cost(
        daily_returns=returns,
        portfolio_value_usd=PORTFOLIO_VALUE_USD,
        holding_period_days=HOLDING_PERIOD_DAYS,
        risk_aversion=RISK_AVERSION,
    )

    with_cost = solve_markowitz_with_transaction_cost(
        daily_returns=returns,
        initial_weights=init_w,
        portfolio_value_usd=PORTFOLIO_VALUE_USD,
        holding_period_days=HOLDING_PERIOD_DAYS,
        risk_aversion=RISK_AVERSION,
        tcost_rate=TCOST_RATE,
    )

    print_weight_table("  Initial Portfolio Weights", with_cost["initial_weights"])
    print_weight_table("  Optimal Weights WITH Transaction Cost", with_cost["weights"])
    print_weight_table("  Optimal Weights WITHOUT Transaction Cost", no_cost["weights"])

    print_trade_table(
        with_cost["initial_usd"],
        with_cost["target_usd"],
        with_cost["trade_usd"],
    )

    print("\n" + sep)
    print("  Portfolio Summary")
    print(sep)
    print(f"  Expected PnL over holding period (USD) : {with_cost['exp_pnl_usd']:>15,.2f}")
    print(f"  Risk penalty term (USD)                : {with_cost['risk_penalty_usd']:>15,.2f}")
    print(f"  Transaction cost (USD)                 : {with_cost['tcost_usd']:>15,.2f}")
    print(f"  Objective / Utility (USD)              : {with_cost['utility_usd']:>15,.2f}")
    print(f"  Turnover (USD)                         : {with_cost['turnover_usd']:>15,.2f}")
    print(f"  Turnover (% of portfolio)              : {with_cost['turnover_pct']*100:>14.2f}%")
    print(f"  Annualised return                      : {with_cost['ann_return']*100:>14.2f}%")
    print(f"  Annualised volatility                  : {with_cost['ann_vol']*100:>14.2f}%")

    print("\n" + sep)
    print("  Comparison: With vs Without Transaction Cost")
    print(sep)
    comparison = pd.DataFrame({
        "Without TC (%)": no_cost["weights"] * 100,
        "With TC (%)": with_cost["weights"] * 100,
        "Difference (%)": (with_cost["weights"] - no_cost["weights"]) * 100,
    })
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda x: f"{x:8.3f}")
    print(comparison.to_string())

    print("\n  Interpretation:")
    print("  - Adding transaction cost discourages large reallocations.")
    print("  - The optimal portfolio stays closer to the initial position when trading is expensive.")
    print("  - Higher turnover leads to a larger cost deducted from utility.")
    print("  - Holding period scaling makes all objective terms comparable in USD.")

    weights_path = os.path.join(SAVE_DIR, "week6_weights_with_transaction_cost.csv")
    trades_path = os.path.join(SAVE_DIR, "week6_rebalancing_trades.csv")
    summary_path = os.path.join(SAVE_DIR, "week6_summary.csv")

    comparison.to_csv(weights_path)

    trades_df = pd.DataFrame({
        "Initial Weight (%)": with_cost["initial_weights"] * 100,
        "Target Weight (%)": with_cost["weights"] * 100,
        "Initial USD": with_cost["initial_usd"],
        "Target USD": with_cost["target_usd"],
        "Trade USD": with_cost["trade_usd"],
    })
    trades_df.to_csv(trades_path)

    summary_df = pd.DataFrame([{
        "Portfolio Value USD": PORTFOLIO_VALUE_USD,
        "Holding Period Days": HOLDING_PERIOD_DAYS,
        "Risk Aversion": RISK_AVERSION,
        "Transaction Cost bps": TCOST_BPS,
        "Transaction Cost USD": with_cost["tcost_usd"],
        "Expected PnL USD": with_cost["exp_pnl_usd"],
        "Risk Penalty USD": with_cost["risk_penalty_usd"],
        "Utility USD": with_cost["utility_usd"],
        "Turnover USD": with_cost["turnover_usd"],
        "Turnover %": with_cost["turnover_pct"] * 100,
        "Annualised Return %": with_cost["ann_return"] * 100,
        "Annualised Volatility %": with_cost["ann_vol"] * 100,
    }])
    summary_df.to_csv(summary_path, index=False)

    print("\n  Files saved to Desktop:")
    print("  -> week6_weights_with_transaction_cost.csv")
    print("  -> week6_rebalancing_trades.csv")
    print("  -> week6_summary.csv")
    print(sep)


if __name__ == "__main__":
    main()