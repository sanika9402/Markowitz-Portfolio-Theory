"""
Application of Markowitz Portfolio Theory -- Week 7 Homework
=============================================================
Active Portfolio Management with Tracking Error Constraint

Goal: Maximize active return while controlling active risk (tracking error)

Active Return    = portfolio_return - benchmark_return
Active Risk      = tracking error = std(active_return)
Information Ratio = Active Return / Tracking Error

Tickers   : MSFT, NVDA, AVGO, BAC, BRO, LMT, ABBV, WMT, CEG, XOM
Benchmark : Equal-weighted portfolio (or can load from S&P500 weights)
Period    : 2020-01-01 to 2024-12-31
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

# -- Configuration -------------------------------------------------------------

STOCKS = ["MSFT", "NVDA", "AVGO", "BAC", "BRO", "LMT", "ABBV", "WMT", "CEG", "XOM"]
START_DATE = "2020-01-01"
END_DATE = "2024-12-31"
TRADING_DAYS = 252
RISK_FREE_RATE = 0.05

# Risk Aversion Parameter (lambda in utility function)
LAMBDA = 5.0

# Tracking Error Constraints to test (annualised)
TRACKING_ERROR_TARGETS = [0.02, 0.04, 0.06, 0.08, 0.10]  # 2% to 10%

SAVE_DIR = os.path.expanduser("~/Desktop")


# -- Data Download -------------------------------------------------------------

def download_data(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices and return daily returns."""
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    returns = raw.pct_change().dropna()
    return returns


# -- Benchmark Construction ----------------------------------------------------

def get_equal_weight_benchmark(tickers: list) -> pd.Series:
    """Create equal-weighted benchmark."""
    n = len(tickers)
    return pd.Series([1/n] * n, index=tickers)


def get_custom_benchmark(tickers: list, weights_file: str = None) -> pd.Series:
    """
    Load custom benchmark weights from CSV file if provided.
    Otherwise use equal weights.
    """
    if weights_file and os.path.exists(weights_file):
        df = pd.read_csv(weights_file, index_col=0)
        return df["weight"].reindex(tickers).fillna(0)
    else:
        return get_equal_weight_benchmark(tickers)


# -- Portfolio Statistics ------------------------------------------------------

def compute_portfolio_stats(
    weights: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
    benchmark_weights: np.ndarray = None
) -> dict:
    """
    Compute portfolio statistics.
    
    Returns:
        - return_ann: Annualised return
        - vol_ann: Annualised volatility
        - sharpe: Sharpe ratio
        - active_return_ann: Annualised active return (if benchmark provided)
        - tracking_error_ann: Annualised tracking error (if benchmark provided)
        - information_ratio: Active return / Tracking error
    """
    ret_daily = weights @ mu
    vol_daily = np.sqrt(weights @ Sigma @ weights)
    
    ret_ann = ret_daily * TRADING_DAYS
    vol_ann = vol_daily * np.sqrt(TRADING_DAYS)
    
    sharpe = (ret_ann - RISK_FREE_RATE) / vol_ann if vol_ann > 0 else 0
    
    stats = {
        "return_ann": ret_ann,
        "vol_ann": vol_ann,
        "sharpe": sharpe,
    }
    
    if benchmark_weights is not None:
        active_weights = weights - benchmark_weights
        active_ret_daily = active_weights @ mu
        active_vol_daily = np.sqrt(active_weights @ Sigma @ active_weights)
        
        stats["active_return_ann"] = active_ret_daily * TRADING_DAYS
        stats["tracking_error_ann"] = active_vol_daily * np.sqrt(TRADING_DAYS)
        stats["information_ratio"] = (
            stats["active_return_ann"] / stats["tracking_error_ann"] 
            if stats["tracking_error_ann"] > 0 else 0
        )
    
    return stats


# -- Active Portfolio Optimization ---------------------------------------------

def optimize_active_portfolio(
    mu: np.ndarray,
    Sigma: np.ndarray,
    benchmark_weights: np.ndarray,
    lambda_risk: float = LAMBDA,
    te_constraint: float = None,
    long_only: bool = True,
) -> dict:
    """
    Maximise: active_return - (lambda/2) * active_variance
    subject to: sum(weights) = 1, tracking_error <= te_constraint (if provided)
    
    Without TE constraint: This is standard mean-variance in active space.
    With TE constraint: Tracking error is capped.
    """
    n = len(mu)
    
    # Objective: maximise active return - risk penalty
    # Equivalent to minimise: -(active_return) + (lambda/2) * active_variance
    def objective(w):
        active = w - benchmark_weights
        active_return_daily = active @ mu
        active_var_daily = active @ Sigma @ active
        return -(active_return_daily - (lambda_risk / 2) * active_var_daily)
    
    # Constraints
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]  # weights sum to 1
    
    # Add tracking error constraint if specified
    if te_constraint is not None:
        # TE constraint in annual terms: sqrt(active @ Sigma_ann @ active) <= te_constraint
        # Sigma_ann = Sigma_daily * 252
        Sigma_ann = Sigma * TRADING_DAYS
        
        def te_constraint_func(w):
            active = w - benchmark_weights
            te_ann = np.sqrt(active @ Sigma_ann @ active)
            return te_constraint - te_ann  # must be >= 0 (SLSQP expects >=0 for inequality)
        
        constraints.append({"type": "ineq", "fun": te_constraint_func})
    
    # Bounds
    if long_only:
        bounds = [(0.0, 1.0)] * n
    else:
        bounds = [(-1.0, 1.0)] * n  # Allow short selling
    
    # Initial guess: benchmark weights
    w0 = benchmark_weights.copy()
    
    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 3000},
    )
    
    if not result.success:
        raise RuntimeError(f"Optimisation failed: {result.message}")
    
    return {
        "weights": result.x,
        "success": result.success,
        "message": result.message,
    }


# -- Efficient Active Frontier -------------------------------------------------

def trace_active_frontier(
    mu: np.ndarray,
    Sigma: np.ndarray,
    benchmark_weights: np.ndarray,
    n_points: int = 50,
) -> pd.DataFrame:
    """
    Trace the efficient active frontier (Information Ratio frontier).
    Vary lambda from low to high to get different active risk levels.
    """
    lambdas = np.logspace(-1, 3, n_points)  # 0.1 to 1000
    frontier = []
    
    for lam in lambdas:
        try:
            res = optimize_active_portfolio(
                mu, Sigma, benchmark_weights, 
                lambda_risk=lam, te_constraint=None
            )
            stats = compute_portfolio_stats(
                res["weights"], mu, Sigma, benchmark_weights
            )
            frontier.append({
                "lambda": lam,
                "active_return_ann": stats["active_return_ann"],
                "tracking_error_ann": stats["tracking_error_ann"],
                "information_ratio": stats["information_ratio"],
                "total_return_ann": stats["return_ann"],
                "total_vol_ann": stats["vol_ann"],
            })
        except Exception:
            pass
    
    return pd.DataFrame(frontier)


# -- ASCII Plot for Active Frontier -------------------------------------------

def plot_active_frontier(frontier: pd.DataFrame, te_targets: list, width=60, height=20):
    """Print ASCII chart of the active efficient frontier."""
    te_min = frontier["tracking_error_ann"].min()
    te_max = frontier["tracking_error_ann"].max()
    ir_min = frontier["information_ratio"].min()
    ir_max = frontier["information_ratio"].max()
    
    grid = [[" "] * width for _ in range(height)]
    
    def to_cell(te, ir):
        x = int((te - te_min) / (te_max - te_min + 1e-9) * (width - 1))
        y = int((ir - ir_min) / (ir_max - ir_min + 1e-9) * (height - 1))
        y = height - 1 - y
        return max(0, min(width-1, x)), max(0, min(height-1, y))
    
    # Plot frontier
    for _, row in frontier.iterrows():
        x, y = to_cell(row["tracking_error_ann"], row["information_ratio"])
        grid[y][x] = "·"
    
    # Mark TE targets
    labels = ["A", "B", "C", "D", "E"]
    for i, te in enumerate(te_targets):
        if i < len(labels):
            # Find closest point on frontier
            closest = frontier.iloc[(frontier["tracking_error_ann"] - te).abs().argmin()]
            x, y = to_cell(closest["tracking_error_ann"], closest["information_ratio"])
            grid[y][x] = labels[i]
    
    print("\n  Active Efficient Frontier (Information Ratio vs Tracking Error)")
    print("  " + "─" * (width + 4))
    for i, row in enumerate(grid):
        ir_label = ir_min + (height - 1 - i) / (height - 1) * (ir_max - ir_min)
        print(f"  {ir_label:5.2f} │ {''.join(row)} │")
    print("  " + " " * 7 + "└" + "─" * width + "┘")
    te_ticks = f"  TE {te_min*100:5.1f}%{' ' * (width - 15)}{te_max*100:5.1f}%"
    print("  " + " " * 7 + te_ticks)
    print("  " + " " * 7 + "← Tracking Error (lower is better for risk control) →")
    
    print("\n  Legend:")
    for i, te in enumerate(te_targets):
        if i < len(labels):
            point = frontier.iloc[(frontier["tracking_error_ann"] - te).abs().argmin()]
            print(f"  [{labels[i]}] TE={te*100:.1f}%  IR={point['information_ratio']:.3f}")


# -- Main ----------------------------------------------------------------------

def main():
    sep = "=" * 85
    print(sep)
    print("  Application of Markowitz Portfolio Theory -- Week 7 Homework")
    print("  Active Portfolio Management with Tracking Error Constraints")
    print(sep)
    print("  Stocks      : " + ", ".join(STOCKS))
    print("  Period      : " + START_DATE + "  ->  " + END_DATE)
    print(f"  Risk Aversion: λ = {LAMBDA}")
    print(f"  Risk-Free    : {RISK_FREE_RATE * 100:.0f}% p.a.")
    print(sep)
    
    # -- Download Data ---------------------------------------------------------
    print("\n  Step 1: Downloading data...")
    returns = download_data(STOCKS, START_DATE, END_DATE)
    print(f"  {len(returns)} trading days loaded.")
    
    # Annualised inputs
    mu = returns.mean().values
    Sigma = returns.cov().values
    
    # -- Benchmark -------------------------------------------------------------
    print("\n  Step 2: Setting benchmark (Equal Weighted)...")
    benchmark_weights = get_equal_weight_benchmark(STOCKS).values
    benchmark_stats = compute_portfolio_stats(benchmark_weights, mu, Sigma)
    print(f"  Benchmark Return: {benchmark_stats['return_ann']*100:.2f}%")
    print(f"  Benchmark Vol   : {benchmark_stats['vol_ann']*100:.2f}%")
    print(f"  Benchmark Sharpe: {benchmark_stats['sharpe']:.4f}")
    
    # -- Active Frontier -------------------------------------------------------
    print("\n  Step 3: Tracing Active Efficient Frontier...")
    frontier = trace_active_frontier(mu, Sigma, benchmark_weights)
    
    # -- Optimise for each TE target -------------------------------------------
    print("\n" + sep)
    print("  Step 4: Optimising Portfolios with Tracking Error Constraints")
    print(sep)
    
    results = []
    print(f"\n  {'TE Target':>12} | {'Active Ret':>12} | {'TE Actual':>12} | {'IR':>10} | {'Total Ret':>12} | {'Total Vol':>12}")
    print("  " + "-" * 85)
    
    for te_target in TRACKING_ERROR_TARGETS:
        try:
            opt = optimize_active_portfolio(
                mu, Sigma, benchmark_weights,
                lambda_risk=LAMBDA,
                te_constraint=te_target,
                long_only=True
            )
            stats = compute_portfolio_stats(
                opt["weights"], mu, Sigma, benchmark_weights
            )
            
            results.append({
                "te_target": te_target,
                "te_actual": stats["tracking_error_ann"],
                "active_return": stats["active_return_ann"],
                "information_ratio": stats["information_ratio"],
                "total_return": stats["return_ann"],
                "total_vol": stats["vol_ann"],
                "sharpe": stats["sharpe"],
                "weights": opt["weights"],
            })
            
            print(f"  {te_target*100:>11.1f}% | {stats['active_return_ann']*100:>11.2f}% | "
                  f"{stats['tracking_error_ann']*100:>11.2f}% | {stats['information_ratio']:>9.3f} | "
                  f"{stats['return_ann']*100:>11.2f}% | {stats['vol_ann']*100:>11.2f}%")
        except Exception as e:
            print(f"  {te_target*100:>11.1f}% | {'FAILED':^40} | {str(e)[:30]}")
    
    # -- Detailed Weights for a Selected TE ------------------------------------
    print("\n" + sep)
    print("  Detailed Portfolio Weights (TE = 4% target)")
    print(sep)
    
    # Find portfolio with target TE closest to 4%
    te_4pct = next((r for r in results if abs(r["te_target"] - 0.04) < 0.01), results[1] if results else None)
    
    if te_4pct:
        print("\n  Benchmark Weights (Equal Weight):")
        for ticker, w in zip(STOCKS, benchmark_weights):
            print(f"    {ticker:<6}: {w*100:6.2f}%")
        
        print("\n  Active Portfolio Weights (TE = 4% target):")
        active_weights = te_4pct["weights"] - benchmark_weights
        for ticker, w, act in zip(STOCKS, te_4pct["weights"], active_weights):
            bar = "█" * int(w * 40)
            act_sign = "+" if act > 0 else ""
            print(f"    {ticker:<6}: {w*100:6.2f}%  {bar}  (active: {act_sign}{act*100:.2f}%)")
        
        print("\n  Portfolio Metrics:")
        print(f"    Total Return      : {te_4pct['total_return']*100:.2f}%")
        print(f"    Total Volatility  : {te_4pct['total_vol']*100:.2f}%")
        print(f"    Active Return     : {te_4pct['active_return']*100:.2f}%")
        print(f"    Tracking Error    : {te_4pct['te_actual']*100:.2f}%")
        print(f"    Information Ratio : {te_4pct['information_ratio']:.4f}")
        print(f"    Sharpe Ratio      : {te_4pct['sharpe']:.4f}")
    
    # -- ASCII Plot ------------------------------------------------------------
    plot_active_frontier(frontier, TRACKING_ERROR_TARGETS[:5])
    
    # -- Interpretation --------------------------------------------------------
    print("\n" + sep)
    print("  Interpretation: Tracking Error and Active Management")
    print(sep)
    print("""
  Key Insights:

  1. Tracking Error vs Active Return Trade-off:
     - Higher tracking error allows more active return potential
     - The Information Ratio measures efficiency of active bets
     - IR = Active Return / Tracking Error

  2. Risk Aversion (λ) Effect:
     - Lower λ = more aggressive, higher active risk
     - Higher λ = more conservative, lower active risk

  3. Active Weights Interpretation:
     - Positive active weight = overweight relative to benchmark (bet on outperformance)
     - Negative active weight = underweight relative to benchmark
     - Sum of active weights = 0 (by construction)

  4. Benchmark Selection:
     - Equal-weighted benchmark gives each stock equal influence
     - Active management tries to overweight winners, underweight losers

  5. Practical Applications:
     - Hedge funds: Target 5-10% tracking error
     - Active mutual funds: Target 2-5% tracking error
     - Enhanced index funds: Target <2% tracking error
    """)
    
    # -- Save Results ----------------------------------------------------------
    results_df = pd.DataFrame([
        {
            "TE_Target_%": r["te_target"] * 100,
            "TE_Actual_%": r["te_actual"] * 100,
            "Active_Return_%": r["active_return"] * 100,
            "Information_Ratio": r["information_ratio"],
            "Total_Return_%": r["total_return"] * 100,
            "Total_Vol_%": r["total_vol"] * 100,
            "Sharpe": r["sharpe"],
        }
        for r in results
    ])
    
    results_path = os.path.join(SAVE_DIR, "week7_active_portfolio_results.csv")
    results_df.to_csv(results_path, index=False)
    
    if te_4pct:
        weights_df = pd.DataFrame({
            "Stock": STOCKS,
            "Benchmark_%": benchmark_weights * 100,
            "Active_Weight_%": te_4pct["weights"] * 100,
            "Active_Deviation_%": (te_4pct["weights"] - benchmark_weights) * 100,
        })
        weights_path = os.path.join(SAVE_DIR, "week7_active_weights.csv")
        weights_df.to_csv(weights_path, index=False)
    
    frontier_path = os.path.join(SAVE_DIR, "week7_active_frontier.csv")
    frontier.to_csv(frontier_path, index=False)
    
    print(f"\n  Files saved to Desktop:")
    print(f"  -> week7_active_portfolio_results.csv")
    print(f"  -> week7_active_frontier.csv")
    if te_4pct:
        print(f"  -> week7_active_weights.csv")
    print(sep)


if __name__ == "__main__":
    main()