"""
Application of Markowitz Portfolio Theory -- Week 6 Homework
=============================================================
Add transaction costs to the Markowitz portfolio model.

Homework requirements from Week 6:
1. Add a transaction cost term to the Markowitz portfolio objective
2. Use either zero initial position or a random initial position
3. Use transaction cost coefficient = 2 bps of trade size in USD
4. Multiply risk/return term by holding period so that all objective terms
   are in consistent USD units

Week 6 idea:
- Start from a current portfolio
- Rebalance into a new portfolio
- Pay transaction cost on the traded USD amount
- Choose the portfolio that maximizes return - risk penalty - transaction cost
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

# =============================================================================
# Configuration
# =============================================================================

STOCKS = ["MSFT", "NVDA", "AVGO", "BAC", "BRO", "LMT", "ABBV", "WMT", "CEG", "XOM"]

START_DATE = "2020-01-01"
END_DATE = "2024-12-31"
TRADING_DAYS = 252

PORTFOLIO_VALUE_USD = 1_000_000
HOLDING_PERIOD_DAYS = 21
RISK_AVERSION = 5.0

TCOST_BPS = 2
TCOST_RATE = TCOST_BPS / 10_000   # 2 bps = 0.0002

USE_RANDOM_INITIAL_POS = True     # change to False for zero initial position
RANDOM_SEED = 42

SAVE_DIR = os.path.expanduser("~/Desktop")

# =============================================================================
# Data Download
# =============================================================================

def download_data(tickers: list, start: str, end: str) -> pd.DataFrame:
    """
    Download adjusted close prices and return clean daily returns.
    """
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    returns = raw.pct_change()
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    return returns


# =============================================================================
# Initial Portfolio
# =============================================================================

def build_initial_weights(tickers: list, use_random: bool = True, seed: int = 42) -> pd.Series:
    """
    Build initial portfolio weights.

    If use_random = True:
        random long-only weights summing to 1
    If use_random = False:
        zero vector
    """
    n = len(tickers)

    if use_random:
        rng = np.random.default_rng(seed)
        raw = rng.random(n)
        w0 = raw / raw.sum()
    else:
        w0 = np.zeros(n)

    return pd.Series(w0, index=tickers)


# =============================================================================
# Markowitz WITHOUT Transaction Cost
# =============================================================================

def solve_markowitz_without_transaction_cost(
    daily_returns: pd.DataFrame,
    portfolio_value_usd: float,
    holding_period_days: int,
    risk_aversion: float,
) -> dict:
    """
    Stable optimization version.

    Original USD objective:
        max H*(mu^T x) - (lambda/2)*H*(x^T Sigma x)

    Since x = V*w, divide objective by V for numerical stability:
        max H*(mu^T w) - (lambda/2)*H*V*(w^T Sigma w)

    This gives the same optimizer solution in w.
    """
    tickers = daily_returns.columns.tolist()
    n = len(tickers)

    mu_daily = daily_returns.mean().values
    Sigma_daily = daily_returns.cov().values

    if not np.isfinite(mu_daily).all() or not np.isfinite(Sigma_daily).all():
        raise RuntimeError("Invalid data: expected returns or covariance contains NaN/inf.")

    def objective(w):
        expected_term = holding_period_days * (mu_daily @ w)
        risk_term = (risk_aversion / 2.0) * holding_period_days * portfolio_value_usd * (w @ Sigma_daily @ w)
        utility = expected_term - risk_term
        return -utility

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * n
    w_start = np.ones(n) / n

    result = minimize(
        objective,
        w_start,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 3000},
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


# =============================================================================
# Markowitz WITH Transaction Cost
# =============================================================================

def solve_markowitz_with_transaction_cost(
    daily_returns: pd.DataFrame,
    initial_weights: pd.Series,
    portfolio_value_usd: float,
    holding_period_days: int,
    risk_aversion: float,
    tcost_rate: float,
) -> dict:
    """
    Stable optimization version.

    Original Week 6 USD objective:
        max H*(mu^T x) - (lambda/2)*H*(x^T Sigma x) - c*sum(|x-x0|)

    Since x = V*w and x0 = V*w0, divide by V for numerical stability:
        max H*(mu^T w) - (lambda/2)*H*V*(w^T Sigma w) - c*sum(|w-w0|)

    This gives the same optimizer solution in weights.
    """
    tickers = daily_returns.columns.tolist()
    n = len(tickers)

    mu_daily = daily_returns.mean().values
    Sigma_daily = daily_returns.cov().values

    if not np.isfinite(mu_daily).all() or not np.isfinite(Sigma_daily).all():
        raise RuntimeError("Invalid data: expected returns or covariance contains NaN/inf.")

    w0 = initial_weights.loc[tickers].values

    def objective(w):
        expected_term = holding_period_days * (mu_daily @ w)
        risk_term = (risk_aversion / 2.0) * holding_period_days * portfolio_value_usd * (w @ Sigma_daily @ w)
        tcost_term = tcost_rate * np.sum(np.abs(w - w0))
        utility = expected_term - risk_term - tcost_term
        return -utility

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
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
        options={"ftol": 1e-9, "maxiter": 3000},
    )

    if not result.success:
        raise RuntimeError("Optimisation failed (with-cost case): " + result.message)

    w_opt = result.x

    # Convert back to USD for reporting
    x0 = portfolio_value_usd * w0
    x_opt = portfolio_value_usd * w_opt

    exp_pnl_usd = holding_period_days * (mu_daily @ x_opt)
    raw_risk_usd = holding_period_days * (x_opt @ Sigma_daily @ x_opt)
    risk_penalty_usd = (risk_aversion / 2.0) * raw_risk_usd
    tcost_usd = tcost_rate * np.sum(np.abs(x_opt - x0))
    utility_usd = exp_pnl_usd - risk_penalty_usd - tcost_usd

    turnover_usd = np.sum(np.abs(x_opt - x0))
    turnover_pct = turnover_usd / portfolio_value_usd

    ann_return = (daily_returns.mean().values @ w_opt) * TRADING_DAYS
    ann_vol = np.sqrt(w_opt @ (daily_returns.cov().values * TRADING_DAYS) @ w_opt)

    return {
        "weights": pd.Series(w_opt, index=tickers),
        "initial_weights": pd.Series(w0, index=tickers),
        "initial_usd": pd.Series(x0, index=tickers),
        "target_usd": pd.Series(x_opt, index=tickers),
        "trade_usd": pd.Series(x_opt - x0, index=tickers),
        "exp_pnl_usd": exp_pnl_usd,
        "raw_risk_usd": raw_risk_usd,
        "risk_penalty_usd": risk_penalty_usd,
        "tcost_usd": tcost_usd,
        "utility_usd": utility_usd,
        "turnover_usd": turnover_usd,
        "turnover_pct": turnover_pct,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
    }


# =============================================================================
# Printing Helpers
# =============================================================================

def print_weight_table(title: str, weights: pd.Series) -> None:
    print("\n" + title)
    print("  " + "-" * 55)
    for ticker, w in weights.sort_values(ascending=False).items():
        bar = "█" * int(w * 40)
        print(f"  {ticker:<6} {w*100:8.2f}%  {bar}")


def print_trade_table(initial_usd: pd.Series, target_usd: pd.Series, trade_usd: pd.Series) -> None:
    print("\n  Rebalancing Trades")
    print("  " + "-" * 82)
    print(f"  {'Ticker':<8}{'Initial USD':>18}{'Target USD':>18}{'Trade USD':>18}{'Action':>12}")
    print("  " + "-" * 82)

    for ticker in initial_usd.index:
        trade = trade_usd[ticker]
        if trade > 1e-8:
            action = "BUY"
        elif trade < -1e-8:
            action = "SELL"
        else:
            action = "HOLD"

        print(
            f"  {ticker:<8}"
            f"{initial_usd[ticker]:>18,.2f}"
            f"{target_usd[ticker]:>18,.2f}"
            f"{trade:>18,.2f}"
            f"{action:>12}"
        )


# =============================================================================
# Main
# =============================================================================

def main():
    sep = "=" * 92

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

    # 1. Download data
    print("\n  Downloading data...")
    returns = download_data(STOCKS, START_DATE, END_DATE)
    print(f"  {len(returns)} trading days loaded.")

    # 2. Initial weights
    init_w = build_initial_weights(
        tickers=STOCKS,
        use_random=USE_RANDOM_INITIAL_POS,
        seed=RANDOM_SEED,
    )

    # 3. Solve without transaction cost
    no_cost = solve_markowitz_without_transaction_cost(
        daily_returns=returns,
        portfolio_value_usd=PORTFOLIO_VALUE_USD,
        holding_period_days=HOLDING_PERIOD_DAYS,
        risk_aversion=RISK_AVERSION,
    )

    # 4. Solve with transaction cost
    with_cost = solve_markowitz_with_transaction_cost(
        daily_returns=returns,
        initial_weights=init_w,
        portfolio_value_usd=PORTFOLIO_VALUE_USD,
        holding_period_days=HOLDING_PERIOD_DAYS,
        risk_aversion=RISK_AVERSION,
        tcost_rate=TCOST_RATE,
    )

    # 5. Print results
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
    print("  - The optimal portfolio stays closer to the initial portfolio when trading is costly.")
    print("  - Higher turnover leads to a larger trading cost deduction.")
    print("  - Return, risk, and transaction cost are all reported in USD consistently.")

    # 6. Save results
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
        "Expected PnL USD": with_cost["exp_pnl_usd"],
        "Risk Penalty USD": with_cost["risk_penalty_usd"],
        "Transaction Cost USD": with_cost["tcost_usd"],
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