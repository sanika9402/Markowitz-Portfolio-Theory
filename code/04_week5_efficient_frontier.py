"""
Application of Markowitz Portfolio Theory -- Week 5 Homework
=============================================================
1. Build the Markowitz Portfolio (Efficient Frontier)
2. Vary risk aversion levels and observe how optimal holdings change
3. Include cash as an asset (zero return, zero variance)

Utility maximised:  U = E[R_p] - (lambda / 2) * Var[R_p]
  -> Equivalent to tracing the efficient frontier as lambda varies

Tickers   : MSFT, NVDA, AVGO, BAC, BRO, LMT, ABBV, WMT, CEG, XOM + CASH
Period    : 2020-01-01 to 2024-12-31
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

# -- Configuration -------------------------------------------------------------

BENCHMARK      = "^GSPC"
STOCKS         = ["MSFT", "NVDA", "AVGO", "BAC", "BRO", "LMT", "ABBV", "WMT", "CEG", "XOM"]
ALL_TICKERS    = [BENCHMARK] + STOCKS
START_DATE     = "2020-01-01"
END_DATE       = "2024-12-31"
RISK_FREE_RATE = 0.05          # annualised cash / risk-free return
TRADING_DAYS   = 252
SAVE_DIR       = os.path.expanduser("~/Desktop")

# Risk aversion levels to test (lambda in utility function)
# Low lambda  = aggressive investor (tolerates high risk)
# High lambda = conservative investor (minimises risk)
RISK_AVERSION_LEVELS = [0.5, 1, 2, 5, 10, 20, 50]


# -- Data Download -------------------------------------------------------------

def download_data(tickers: list, start: str, end: str) -> pd.DataFrame:
    raw     = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    returns = raw.pct_change().dropna()
    return returns


# -- Add Cash ------------------------------------------------------------------

def add_cash(returns: pd.DataFrame, rf_rate: float, trading_days: int) -> pd.DataFrame:
    """
    Append a CASH column with constant daily return = rf_rate / trading_days.
    Cash has zero variance and zero correlation with all stocks.
    """
    daily_rf            = rf_rate / trading_days
    returns_with_cash   = returns.copy()
    returns_with_cash["CASH"] = daily_rf
    return returns_with_cash


# -- Markowitz Portfolio -------------------------------------------------------

def markowitz_portfolio(
    ann_returns: pd.Series,
    ann_cov:     pd.DataFrame,
    lam:         float,
) -> dict:
    """
    Maximise the mean-variance utility function:
        U = mu^T w  -  (lam / 2) * w^T Sigma w

    Equivalent to:
        min  (lam / 2) * w^T Sigma w  -  mu^T w

    subject to:
        sum(w) = 1
        w_i >= 0   (long-only + cash allowed)

    Parameters
    ----------
    ann_returns : annualised expected return vector
    ann_cov     : annualised covariance matrix
    lam         : risk aversion coefficient

    Returns
    -------
    dict with weights, expected return, volatility, sharpe ratio, utility
    """
    n       = len(ann_returns)
    mu      = ann_returns.values
    Sigma   = ann_cov.values
    tickers = ann_returns.index.tolist()

    def neg_utility(w):
        port_ret = mu @ w
        port_var = w @ Sigma @ w
        return -(port_ret - (lam / 2) * port_var)

    def neg_utility_grad(w):
        return -(mu - lam * Sigma @ w)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    bounds      = [(0.0, 1.0)] * n
    w0          = np.ones(n) / n

    result = minimize(
        neg_utility,
        w0,
        jac         = neg_utility_grad,
        method      = "SLSQP",
        bounds      = bounds,
        constraints = constraints,
        options     = {"ftol": 1e-12, "maxiter": 2000},
    )

    if not result.success:
        raise RuntimeError(f"lambda={lam}: Optimisation failed: {result.message}")

    w           = result.x
    port_ret    = mu @ w
    port_var    = w @ Sigma @ w
    port_vol    = np.sqrt(port_var)
    sharpe      = (port_ret - RISK_FREE_RATE) / port_vol if port_vol > 0 else 0.0
    utility     = port_ret - (lam / 2) * port_var

    return {
        "weights":    pd.Series(w, index=tickers),
        "ann_return": port_ret,
        "ann_vol":    port_vol,
        "sharpe":     sharpe,
        "utility":    utility,
    }


# -- Efficient Frontier --------------------------------------------------------

def efficient_frontier(
    ann_returns: pd.Series,
    ann_cov:     pd.DataFrame,
    n_points:    int = 200,
) -> pd.DataFrame:
    """
    Trace the efficient frontier by sweeping lambda from very low to very high.
    Returns a DataFrame of (volatility, return) pairs on the frontier.
    """
    lambdas = np.logspace(-1, 3, n_points)   # 0.1 to 1000
    frontier = []
    for lam in lambdas:
        try:
            res = markowitz_portfolio(ann_returns, ann_cov, lam)
            frontier.append({
                "lambda":      lam,
                "ann_vol":     res["ann_vol"],
                "ann_return":  res["ann_return"],
                "sharpe":      res["sharpe"],
            })
        except Exception:
            pass
    return pd.DataFrame(frontier)


# -- ASCII Efficient Frontier --------------------------------------------------

def plot_ascii_frontier(frontier: pd.DataFrame, portfolios: list, width=60, height=20):
    """Print a simple ASCII efficient frontier chart."""
    vol_min = frontier["ann_vol"].min()
    vol_max = frontier["ann_vol"].max()
    ret_min = frontier["ann_return"].min()
    ret_max = frontier["ann_return"].max()

    grid = [[" "] * width for _ in range(height)]

    def to_cell(vol, ret):
        x = int((vol - vol_min) / (vol_max - vol_min + 1e-9) * (width - 1))
        y = int((ret - ret_min) / (ret_max - ret_min + 1e-9) * (height - 1))
        y = height - 1 - y
        return max(0, min(width-1, x)), max(0, min(height-1, y))

    for _, row in frontier.iterrows():
        x, y = to_cell(row["ann_vol"], row["ann_return"])
        grid[y][x] = "·"

    labels = ["A", "B", "C", "D", "E", "F", "G"]
    for i, p in enumerate(portfolios):
        if i < len(labels):
            x, y = to_cell(p["ann_vol"], p["ann_return"])
            grid[y][x] = labels[i]

    print("\n  Efficient Frontier (ASCII)")
    print("  " + "─" * (width + 4))
    for i, row in enumerate(grid):
        ret_label = ret_min + (height - 1 - i) / (height - 1) * (ret_max - ret_min)
        print(f"  {ret_label*100:5.1f}% │ {''.join(row)} │")
    print("  " + " " * 7 + "└" + "─" * width + "┘")
    vol_ticks = f"  {vol_min*100:5.1f}%{' ' * (width - 10)}{vol_max*100:5.1f}%"
    print("  " + " " * 7 + vol_ticks)
    print("  " + " " * 12 + "← Volatility (lower is left) →")

    print("\n  Legend:")
    for i, p in enumerate(portfolios):
        if i < len(labels):
            print(f"  [{labels[i]}] lambda={p['lambda']:>5}  "
                  f"Return={p['ann_return']*100:6.2f}%  "
                  f"Vol={p['ann_vol']*100:6.2f}%  "
                  f"Sharpe={p['sharpe']:.4f}")


# -- Main ----------------------------------------------------------------------

def main():
    sep = "=" * 75
    print(sep)
    print("  Application of Markowitz Portfolio Theory -- Week 5 Homework")
    print("  Markowitz Portfolio | Risk Aversion Sweep | Cash Included")
    print(sep)
    print("  Stocks  : " + ", ".join(STOCKS) + " + CASH")
    print("  Period  : " + START_DATE + "  ->  " + END_DATE)
    print("  Cash Rf : " + str(int(RISK_FREE_RATE * 100)) + "% p.a.")
    print(sep)

    # -- Download & Prep -------------------------------------------------------
    print("\n  Downloading data...")
    raw_returns   = download_data(ALL_TICKERS, START_DATE, END_DATE)
    stock_returns = raw_returns[STOCKS]

    # Add cash column
    all_returns   = add_cash(stock_returns, RISK_FREE_RATE, TRADING_DAYS)
    assets        = all_returns.columns.tolist()   # 10 stocks + CASH
    print(f"  {len(raw_returns)} trading days loaded.")
    print(f"  Assets: {', '.join(assets)}\n")

    # Annualised inputs
    ann_returns = all_returns.mean() * TRADING_DAYS
    ann_cov     = all_returns.cov()  * TRADING_DAYS

    # -- Risk Aversion Sweep ---------------------------------------------------
    print(sep)
    print("  Markowitz Portfolio -- Risk Aversion Levels (lambda)")
    print(sep)
    print(f"\n  {'lambda':>8} | {'Return':>8} | {'Vol':>8} | {'Sharpe':>8} | {'Cash%':>7} | Top Holdings")
    print("  " + "-" * 75)

    results_list = []
    for lam in RISK_AVERSION_LEVELS:
        res     = markowitz_portfolio(ann_returns, ann_cov, lam)
        w       = res["weights"]
        cash_w  = w.get("CASH", 0.0)

        # Top 3 stock holdings (excluding cash)
        stock_w = w.drop("CASH").sort_values(ascending=False)
        top3    = ", ".join(f"{t}:{v*100:.1f}%" for t, v in stock_w.head(3).items() if v > 0.005)

        print(f"  {lam:>8.1f} | {res['ann_return']*100:>7.2f}% | {res['ann_vol']*100:>7.2f}% | "
              f"{res['sharpe']:>8.4f} | {cash_w*100:>6.1f}% | {top3}")

        results_list.append({"lambda": lam, **res, "weights": w})

    # -- Detailed Weights Table ------------------------------------------------
    print("\n\n" + sep)
    print("  Full Weight Breakdown by Risk Aversion Level")
    print(sep)

    weight_df = pd.DataFrame(
        {f"λ={r['lambda']}": r["weights"] * 100 for r in results_list},
        index=assets,
    )
    pd.set_option("display.float_format", lambda x: f"{x:7.2f}")
    pd.set_option("display.width", 120)
    print(weight_df.to_string())

    # -- Efficient Frontier ----------------------------------------------------
    print("\n\n" + sep)
    print("  Efficient Frontier")
    print(sep)
    frontier = efficient_frontier(ann_returns, ann_cov)

    # Collect key portfolios for labelling on the chart
    chart_portfolios = [
        {**r, "lambda": r["lambda"]}
        for r in results_list
    ]

    plot_ascii_frontier(frontier, chart_portfolios)

    # -- Interpretation --------------------------------------------------------
    print("\n\n" + sep)
    print("  Interpretation: Effect of Risk Aversion")
    print(sep)
    print("""
  Low lambda (aggressive investor):
    - Concentrates in high-return, high-risk stocks (e.g. NVDA, MSFT)
    - Near 0% in cash
    - Higher expected return, but also higher volatility

  High lambda (conservative investor):
    - Diversifies broadly across lower-volatility stocks
    - Allocates a significant portion to cash (near risk-free return)
    - Lower expected return, but much lower volatility

  Cash inclusion effect:
    - Acts as a 'safe haven' asset with zero variance
    - Conservative investors hold more cash to dampen portfolio risk
    - Aggressive investors avoid cash (opportunity cost too high)

  Key insight:
    - The efficient frontier shows all optimal risk-return tradeoffs
    - Markowitz portfolios dominate equal-weight or stock-only portfolios
      in terms of achieving a given return at lower risk
    """)

    # -- Save Results ----------------------------------------------------------
    frontier_path = os.path.join(SAVE_DIR, "week5_efficient_frontier.csv")
    weights_path  = os.path.join(SAVE_DIR, "week5_markowitz_weights.csv")

    frontier.to_csv(frontier_path, index=False)
    weight_df.to_csv(weights_path)

    print(f"  Files saved to Desktop:")
    print(f"  -> week5_efficient_frontier.csv")
    print(f"  -> week5_markowitz_weights.csv")
    print(sep)


if __name__ == "__main__":
    main()