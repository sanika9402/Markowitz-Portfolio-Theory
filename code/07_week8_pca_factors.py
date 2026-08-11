"""
Application of Markowitz Portfolio Theory -- Week 8 Homework
=============================================================
PCA Factor Models for Portfolio Construction

Goal: Use PCA to estimate factor-based covariance matrix and build optimal portfolios

Why PCA?
- Reduces estimation error in covariance matrix
- Handles N > T problem (more stocks than time periods)
- Identifies main sources of common variation

Tickers   : MSFT, NVDA, AVGO, BAC, BRO, LMT, ABBV, WMT, CEG, XOM
Period    : 2020-01-01 to 2024-12-31
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.decomposition import PCA
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# -- Configuration -------------------------------------------------------------

STOCKS = ["MSFT", "NVDA", "AVGO", "BAC", "BRO", "LMT", "ABBV", "WMT", "CEG", "XOM"]
START_DATE = "2020-01-01"
END_DATE = "2024-12-31"
TRADING_DAYS = 252
RISK_FREE_RATE = 0.05
LAMBDA = 5.0  # Risk aversion parameter

# Number of PCA factors to test
N_FACTORS_LIST = [1, 2, 3, 4, 5, 6, 7, 8, 9]

SAVE_DIR = os.path.expanduser("~/Desktop")


# -- Data Download -------------------------------------------------------------

def download_data(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices and return daily returns."""
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    returns = raw.pct_change().dropna()
    return returns


# -- PCA Covariance Estimation -------------------------------------------------

def compute_pca_covariance(returns: pd.DataFrame, n_factors: int) -> dict:
    """
    Estimate covariance matrix using PCA factor model.
    
    Model: R = F * V' + epsilon
    where:
        F = factor returns (n_samples x n_factors)
        V = factor loadings (n_assets x n_factors)
    
    Covariance: Sigma = V * Sigma_F * V' + D
    where:
        Sigma_F = factor covariance matrix
        D = diagonal matrix of idiosyncratic variances
    """
    # Standardise returns for PCA (mean = 0, unit variance)
    returns_centered = returns - returns.mean()
    
    # Perform PCA
    pca = PCA(n_components=n_factors)
    factor_returns = pca.fit_transform(returns_centered)  # T x K
    factor_loadings = pca.components_.T  # N x K
    
    # Explained variance ratio (for interpretation)
    explained_var = pca.explained_variance_ratio_
    cumulative_var = np.cumsum(explained_var)
    
    # Factor covariance matrix (diagonal since PCA factors are orthogonal)
    Sigma_F = np.diag(pca.explained_variance_)
    
    # Common factor covariance: V * Sigma_F * V'
    common_cov = factor_loadings @ Sigma_F @ factor_loadings.T
    
    # Idiosyncratic variance (residuals)
    residuals = returns_centered - factor_returns @ factor_loadings.T
    idiosyncratic_var = np.var(residuals, axis=0, ddof=1)
    D = np.diag(idiosyncratic_var)
    
    # Total covariance matrix
    Sigma_pca = common_cov + D
    
    return {
        "Sigma_pca": Sigma_pca,
        "common_cov": common_cov,
        "idiosyncratic_var": idiosyncratic_var,
        "factor_loadings": factor_loadings,
        "factor_returns": factor_returns,
        "explained_var_ratio": explained_var,
        "cumulative_var_ratio": cumulative_var,
        "n_factors": n_factors,
    }


# -- Markowitz Portfolio Optimization ------------------------------------------

def optimize_markowitz(
    mu: np.ndarray,
    Sigma: np.ndarray,
    lambda_risk: float = LAMBDA,
    long_only: bool = True,
) -> dict:
    """
    Maximise: mu'w - (lambda/2) * w'Sigma w
    subject to: sum(w) = 1, w_i >= 0 (long-only)
    """
    n = len(mu)
    
    def objective(w):
        return -(w @ mu - (lambda_risk / 2) * w @ Sigma @ w)
    
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
    
    if long_only:
        bounds = [(0.0, 1.0)] * n
    else:
        bounds = [(-1.0, 1.0)] * n
    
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
        raise RuntimeError(f"Optimisation failed: {result.message}")
    
    # Compute portfolio statistics
    ret_ann = (result.x @ mu) * TRADING_DAYS
    vol_ann = np.sqrt(result.x @ Sigma @ result.x) * np.sqrt(TRADING_DAYS)
    sharpe = (ret_ann - RISK_FREE_RATE) / vol_ann if vol_ann > 0 else 0
    
    return {
        "weights": result.x,
        "return_ann": ret_ann,
        "vol_ann": vol_ann,
        "sharpe": sharpe,
        "success": result.success,
    }


# -- Compare Sample vs PCA Covariance ------------------------------------------

def compare_covariance_estimators(returns: pd.DataFrame, n_factors: int) -> dict:
    """
    Compare sample covariance vs PCA covariance.
    """
    n_assets = returns.shape[1]
    tickers = returns.columns.tolist()
    
    # Sample covariance matrix (annualised)
    Sigma_sample = returns.cov().values * TRADING_DAYS
    mu = returns.mean().values
    
    # PCA covariance matrix
    pca_result = compute_pca_covariance(returns, n_factors)
    Sigma_pca = pca_result["Sigma_pca"] * TRADING_DAYS
    
    # Optimise with sample covariance
    opt_sample = optimize_markowitz(mu, Sigma_sample)
    
    # Optimise with PCA covariance
    opt_pca = optimize_markowitz(mu, Sigma_pca)
    
    # Evaluate sample portfolio on PCA covariance (out-of-sample test)
    # Using the weights from sample optimisation but computing risk with PCA
    out_of_sample_vol = np.sqrt(opt_sample["weights"] @ Sigma_pca @ opt_sample["weights"])
    out_of_sample_vol_ann = out_of_sample_vol * np.sqrt(TRADING_DAYS)
    
    return {
        "n_factors": n_factors,
        "sample_weights": opt_sample["weights"],
        "pca_weights": opt_pca["weights"],
        "sample_return": opt_sample["return_ann"],
        "sample_vol": opt_sample["vol_ann"],
        "sample_sharpe": opt_sample["sharpe"],
        "pca_return": opt_pca["return_ann"],
        "pca_vol": opt_pca["vol_ann"],
        "pca_sharpe": opt_pca["sharpe"],
        "out_of_sample_vol": out_of_sample_vol_ann,
        "explained_var": pca_result["cumulative_var_ratio"][-1],
    }


# -- Risk Decomposition --------------------------------------------------------

def decompose_portfolio_risk(
    weights: np.ndarray,
    pca_result: dict,
) -> pd.DataFrame:
    """
    Decompose portfolio risk into common factor risk and idiosyncratic risk.
    """
    w = weights.reshape(-1, 1)
    
    # Common factor variance contribution
    common_risk = (w.T @ pca_result["common_cov"] @ w)[0, 0] * TRADING_DAYS
    
    # Idiosyncratic variance contribution
    D_ann = pca_result["idiosyncratic_var"] * TRADING_DAYS
    idio_risk = (w.T @ np.diag(D_ann) @ w)[0, 0]
    
    total_risk = common_risk + idio_risk
    total_vol = np.sqrt(total_risk)
    
    return {
        "common_risk_pct": common_risk / total_risk * 100,
        "idio_risk_pct": idio_risk / total_risk * 100,
        "common_vol": np.sqrt(common_risk),
        "idio_vol": np.sqrt(idio_risk),
        "total_vol": total_vol,
    }


# -- Principal Component Analysis Visualization ---------------------------------

def analyze_pca_factors(returns: pd.DataFrame, n_factors: int = 3):
    """
    Analyse and interpret PCA factors.
    """
    pca_result = compute_pca_covariance(returns, n_factors)
    
    print(f"\n  PCA Factor Analysis (K = {n_factors} factors)")
    print("  " + "-" * 55)
    
    print("\n  Explained Variance Ratio:")
    for i, var in enumerate(pca_result["explained_var_ratio"]):
        print(f"    PC{i+1}: {var*100:.2f}%")
    print(f"    Cumulative: {pca_result['cumulative_var_ratio'][-1]*100:.2f}%")
    
    print("\n  Factor Loadings (Top 3 weights per factor):")
    tickers = returns.columns.tolist()
    loadings = pca_result["factor_loadings"]
    
    for f in range(min(n_factors, 5)):
        loading_series = pd.Series(loadings[:, f], index=tickers)
        top = loading_series.abs().sort_values(ascending=False).head(3)
        print(f"\n    PC{f+1}:")
        for ticker, loading in top.items():
            sign = "+" if loading > 0 else "-"
            print(f"      {ticker:<6}: {sign}{abs(loading):.4f}")
    
    return pca_result


# -- ASCII Comparison Chart ----------------------------------------------------

def print_comparison_table(comparisons: list):
    """Print formatted comparison table."""
    print("\n  " + "=" * 95)
    print("  Comparison: Sample Covariance vs PCA Covariance")
    print("  " + "=" * 95)
    print(f"  {'K':>4} | {'Expl.Var':>9} | {'Sample Ret':>11} | {'Sample Vol':>11} | "
          f"{'PCA Ret':>11} | {'PCA Vol':>11} | {'PCA Sharpe':>12} | {'OOS Vol':>10}")
    print("  " + "-" * 95)
    
    for comp in comparisons:
        print(f"  {comp['n_factors']:>4} | {comp['explained_var']*100:>8.2f}% | "
              f"{comp['sample_return']*100:>10.2f}% | {comp['sample_vol']*100:>10.2f}% | "
              f"{comp['pca_return']*100:>10.2f}% | {comp['pca_vol']*100:>10.2f}% | "
              f"{comp['pca_sharpe']:>11.4f} | {comp['out_of_sample_vol']*100:>9.2f}%")


# -- Main ----------------------------------------------------------------------

def main():
    sep = "=" * 95
    print(sep)
    print("  Application of Markowitz Portfolio Theory -- Week 8 Homework")
    print("  PCA Factor Models for Portfolio Construction")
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
    print(f"  Assets: {returns.shape[1]}, Time periods: {returns.shape[0]}")
    
    # -- PCA Factor Analysis ---------------------------------------------------
    print("\n" + sep)
    print("  Step 2: Principal Component Analysis")
    print(sep)
    
    # Analyse with different numbers of factors
    for k in [1, 2, 3, 4]:
        analyze_pca_factors(returns, k)
    
    # -- Compare Covariance Estimators -----------------------------------------
    print("\n" + sep)
    print("  Step 3: Comparing Sample vs PCA Covariance Matrices")
    print(sep)
    
    comparisons = []
    for k in N_FACTORS_LIST:
        try:
            comp = compare_covariance_estimators(returns, k)
            comparisons.append(comp)
        except Exception as e:
            print(f"  Warning: Failed for K={k}: {e}")
    
    print_comparison_table(comparisons)
    
    # -- Optimal Portfolio with Selected K -------------------------------------
    print("\n" + sep)
    print("  Step 4: Optimal Portfolio (Selected K = 3 factors)")
    print(sep)
    
    n_factors_optimal = 3  # Typically captures ~80-90% of variance
    mu = returns.mean().values
    pca_result = compute_pca_covariance(returns, n_factors_optimal)
    Sigma_pca = pca_result["Sigma_pca"] * TRADING_DAYS
    
    opt_portfolio = optimize_markowitz(mu, Sigma_pca)
    
    print("\n  Optimal Portfolio Weights (PCA with 3 factors):")
    for ticker, w in zip(STOCKS, opt_portfolio["weights"]):
        bar = "█" * int(w * 40)
        print(f"    {ticker:<6}: {w*100:6.2f}%  {bar}")
    
    print("\n  Portfolio Metrics (Annualised):")
    print(f"    Expected Return  : {opt_portfolio['return_ann']*100:.2f}%")
    print(f"    Volatility       : {opt_portfolio['vol_ann']*100:.2f}%")
    print(f"    Sharpe Ratio     : {opt_portfolio['sharpe']:.4f}")
    
    # -- Risk Decomposition ----------------------------------------------------
    risk_decomp = decompose_portfolio_risk(opt_portfolio["weights"], pca_result)
    
    print("\n  Risk Decomposition (PCA factors):")
    print(f"    Common Factor Risk: {risk_decomp['common_risk_pct']:.1f}% of total")
    print(f"    Idiosyncratic Risk: {risk_decomp['idio_risk_pct']:.1f}% of total")
    print(f"    Common Volatility : {risk_decomp['common_vol']*100:.2f}%")
    print(f"    Idiosyncratic Vol : {risk_decomp['idio_vol']*100:.2f}%")
    
    # -- Compare Portfolio Weights Across K ------------------------------------
    print("\n" + sep)
    print("  Step 5: Portfolio Weights vs Number of Factors")
    print(sep)
    
    # Create weights table for different K values
    weights_by_k = pd.DataFrame(index=STOCKS)
    for comp in comparisons[:6]:  # First 6 K values
        weights_by_k[f"K={comp['n_factors']}"] = comp["pca_weights"] * 100
    
    weights_by_k["Sample"] = comparisons[0]["sample_weights"] * 100 if comparisons else 0
    
    print("\n  Portfolio Weights (%) for Different Numbers of PCA Factors:")
    print(weights_by_k.round(2).to_string())
    
    # -- Interpretation --------------------------------------------------------
    print("\n" + sep)
    print("  Interpretation: PCA Factor Models for Portfolio Construction")
    print(sep)
    print("""
  Key Insights:

  1. Why PCA Works for Covariance Estimation:
     - Reduces dimensionality: N×N matrix → K×K factor matrix + N variances
     - Less noise: Factors capture systematic co-movement
     - More stable: Especially when N > T (more stocks than time periods)

  2. Number of Factors (K) Selection:
     - Too few factors: Miss important risk sources
     - Too many factors: Overfitting, reintroduces noise
     - Rule of thumb: Choose K where cumulative explained variance > 80%
     - Alternative: Kaiser criterion (eigenvalues > 1 in standardised data)

  3. PCA vs Sample Covariance:
     - Sample covariance works well when T >> N
     - PCA covariance is more robust when N is large relative to T
     - PCA portfolios often have better out-of-sample performance

  4. Risk Decomposition:
     - Common factor risk = risk from systematic sources
     - Idiosyncratic risk = stock-specific risk (diversifiable)
     - Diversification reduces idiosyncratic risk

  5. Factor Interpretation:
     - PC1 often represents "market" factor (all stocks move together)
     - PC2, PC3 may represent sector or style factors
     - Loadings indicate how much each stock is exposed to each factor

  6. Practical Applications:
     - Risk management: Monitor factor exposures
     - Performance attribution: Decompose returns by factor
     - Portfolio construction: Target specific factor exposures
    """)
    
    # -- Save Results ----------------------------------------------------------
    # Save PCA results
    pca_results_df = pd.DataFrame({
        "K": [c["n_factors"] for c in comparisons],
        "Explained_Var_%": [c["explained_var"] * 100 for c in comparisons],
        "Sample_Return_%": [c["sample_return"] * 100 for c in comparisons],
        "Sample_Vol_%": [c["sample_vol"] * 100 for c in comparisons],
        "Sample_Sharpe": [c["sample_sharpe"] for c in comparisons],
        "PCA_Return_%": [c["pca_return"] * 100 for c in comparisons],
        "PCA_Vol_%": [c["pca_vol"] * 100 for c in comparisons],
        "PCA_Sharpe": [c["pca_sharpe"] for c in comparisons],
        "OOS_Vol_%": [c["out_of_sample_vol"] * 100 for c in comparisons],
    })
    
    pca_results_path = os.path.join(SAVE_DIR, "week8_pca_comparison.csv")
    pca_results_df.to_csv(pca_results_path, index=False)
    
    # Save factor loadings
    pca_optimal = compute_pca_covariance(returns, n_factors_optimal)
    loadings_df = pd.DataFrame(
        pca_optimal["factor_loadings"],
        index=STOCKS,
        columns=[f"PC{i+1}" for i in range(n_factors_optimal)]
    )
    loadings_path = os.path.join(SAVE_DIR, "week8_pca_factor_loadings.csv")
    loadings_df.to_csv(loadings_path)
    
    # Save optimal portfolio weights
    weights_df = weights_by_k.copy()
    weights_path = os.path.join(SAVE_DIR, "week8_portfolio_weights_by_k.csv")
    weights_df.to_csv(weights_path)
    
    print(f"\n  Files saved to Desktop:")
    print(f"  -> week8_pca_comparison.csv")
    print(f"  -> week8_pca_factor_loadings.csv")
    print(f"  -> week8_portfolio_weights_by_k.csv")
    print(sep)


if __name__ == "__main__":
    main()