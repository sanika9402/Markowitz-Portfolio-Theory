"""
Project Analysis -- Portfolio Analysis (6 stocks, 3 sectors)
=============================================================
Python version of the full project analysis script.

Downloads price data from Yahoo Finance, then computes:
  - Returns and cumulative growth
  - Sector analysis
  - Risk metrics, covariance / correlation
  - Equal-weight and value-weight portfolios
  - VaR / Expected Shortfall
  - Efficient frontier (MVP + tangency)
  - Diversified portfolios (MDP, ERC, MTD)

Tickers : MSFT, NVDA, BAC, C, ABBV, PFE
Sectors : Technology, Financials, Healthcare
Period  : 2019-01-01 to 2024-12-31
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize

# -- Configuration -------------------------------------------------------------

TICKERS = ["MSFT", "NVDA", "BAC", "C", "ABBV", "PFE"]
SECTORS = pd.DataFrame({
    "symbol": TICKERS,
    "sector": [
        "Technology", "Technology",
        "Financials", "Financials",
        "Healthcare", "Healthcare",
    ],
})

START_DATE = "2019-01-01"
END_DATE = "2024-12-31"
TRADING_DAYS = 252
RF_ANNUAL = 0.02
SAVE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


# -- Helpers -------------------------------------------------------------------

def annualized_return(returns: pd.Series, periods_per_year: int) -> float:
    """Compound returns into an annualized figure."""
    clean = returns.dropna()
    if len(clean) == 0:
        return np.nan
    growth = (1 + clean).prod()
    return float(growth ** (periods_per_year / len(clean)) - 1)


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.maximum(weights, 0.0)
    total = weights.sum()
    if total <= 0:
        return np.ones(len(weights)) / len(weights)
    return weights / total


# -- 1) Download price data ----------------------------------------------------

def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
        adjusted = raw["Adj Close"]
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
        adjusted = raw[["Adj Close"]].rename(columns={"Adj Close": tickers[0]})

    close = close[tickers].dropna(how="all")
    adjusted = adjusted[tickers].dropna(how="all")
    return close, adjusted


# -- 2) Returns ----------------------------------------------------------------

def build_returns(close: pd.DataFrame, adjusted: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for ticker in close.columns:
        frame = pd.DataFrame({
            "date": close.index,
            "symbol": ticker,
            "close": close[ticker].values,
            "adjusted": adjusted[ticker].values,
        })
        frame["price_ret"] = frame["close"].pct_change()
        frame["total_ret"] = frame["adjusted"].pct_change()
        frame["log_ret"] = np.log(frame["adjusted"] / frame["adjusted"].shift(1))
        frames.append(frame)
    returns = pd.concat(frames, ignore_index=True).dropna(subset=["total_ret"])
    return returns


# -- 3) Cumulative returns -----------------------------------------------------

def cumulative_by_stock(returns: pd.DataFrame) -> pd.DataFrame:
    out = returns.copy()
    out["cum_simple"] = out.groupby("symbol")["total_ret"].transform(lambda s: (1 + s).cumprod())
    out["cum_log"] = out.groupby("symbol")["log_ret"].transform(lambda s: np.exp(s.cumsum()))
    return out


# -- 4) Sector aggregation -----------------------------------------------------

def sector_daily_returns(returns: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
    merged = returns.merge(sectors, on="symbol", how="left")
    sector = (
        merged.groupby(["date", "sector"], as_index=False)
        .agg(ret_total=("total_ret", "mean"), ret_log=("log_ret", "mean"))
    )
    sector["cum_total"] = sector.groupby("sector")["ret_total"].transform(lambda s: (1 + s).cumprod())
    sector["cum_log"] = sector.groupby("sector")["ret_log"].transform(lambda s: np.exp(s.cumsum()))
    return sector


# -- 5) Risk metrics -----------------------------------------------------------

def risk_table(wide_returns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker in wide_returns.columns:
        series = wide_returns[ticker].dropna()
        rows.append({
            "symbol": ticker,
            "mean_daily": series.mean(),
            "var_daily": series.var(),
            "sd_daily": series.std(),
            "ann_return": annualized_return(series, TRADING_DAYS),
            "ann_sd": series.std() * np.sqrt(TRADING_DAYS),
        })
    return pd.DataFrame(rows)


# -- 6) Static-weight portfolios ----------------------------------------------

def static_weight_portfolio(wide_returns: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    weights = normalize_weights(np.asarray(weights, dtype=float))
    filled = wide_returns.fillna(0.0)
    daily_ret = filled.values @ weights
    return pd.DataFrame({
        "date": filled.index,
        "daily_ret": daily_ret,
        "port_value": np.cumprod(1 + daily_ret),
    })


# -- 7) VaR / ES ---------------------------------------------------------------

def gaussian_var(returns: np.ndarray, p: float = 0.95) -> float:
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    z = stats.norm.ppf(1 - p)
    return float(-(mu + sigma * z))


def gaussian_es(returns: np.ndarray, p: float = 0.95) -> float:
    mu = np.mean(returns)
    sigma = np.std(returns, ddof=1)
    alpha = 1 - p
    z = stats.norm.ppf(alpha)
    return float(-mu + sigma * stats.norm.pdf(z) / alpha)


def historical_var(returns: np.ndarray, p: float = 0.95) -> float:
    return float(-np.quantile(returns, 1 - p))


def historical_es(returns: np.ndarray, p: float = 0.95) -> float:
    cutoff = np.quantile(returns, 1 - p)
    tail = returns[returns <= cutoff]
    return float(-np.mean(tail)) if len(tail) else np.nan


# -- 8) Efficient frontier -----------------------------------------------------

def monthly_returns(adjusted: pd.DataFrame) -> pd.DataFrame:
    monthly = adjusted.resample("ME").last().pct_change().dropna(how="any")
    return monthly[TICKERS]


def efficient_frontier(mu: np.ndarray, sigma: np.ndarray, n_points: int = 50) -> pd.DataFrame:
    n = len(mu)
    targets = np.linspace(mu.min() * 0.9, mu.max() * 1.1, n_points)
    rows = []

    for target in targets:
        def objective(w):
            return float(w @ sigma @ w)

        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w: float(w @ mu) - target},
        ]
        bounds = [(0.0, 1.0)] * n
        x0 = np.ones(n) / n
        result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)

        if not result.success:
            continue

        w = normalize_weights(result.x)
        rows.append({
            "tgt_return": target,
            "tgt_sd": float(np.sqrt(w @ sigma @ w)),
            "weights": w,
        })

    frontier = pd.DataFrame(rows)
    if frontier.empty:
        raise RuntimeError("Efficient frontier optimization failed for all target returns.")

    frontier["ann_return"] = (1 + frontier["tgt_return"]) ** 12 - 1
    frontier["ann_sd"] = frontier["tgt_sd"] * np.sqrt(12)
    return frontier


# -- 9) Diversified portfolios -------------------------------------------------

def portfolio_stats_monthly(weights: np.ndarray, monthly: pd.DataFrame) -> dict:
    w = normalize_weights(weights)
    port = monthly.values @ w
    return {
        "ann_return": annualized_return(pd.Series(port), 12),
        "ann_sd": float(np.std(port, ddof=1) * np.sqrt(12)),
    }


def most_diversified_portfolio(sigma: np.ndarray) -> np.ndarray:
    n = sigma.shape[0]
    sigma_vec = np.sqrt(np.diag(sigma))

    def objective(w):
        w = normalize_weights(w)
        port_sd = np.sqrt(w @ sigma @ w)
        return -float(np.sum(w * sigma_vec) / port_sd)

    result = minimize(
        objective,
        np.ones(n) / n,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    return normalize_weights(result.x)


def equal_risk_contribution(sigma: np.ndarray) -> np.ndarray:
    n = sigma.shape[0]

    def objective(w):
        w = normalize_weights(w)
        port_sd = np.sqrt(w @ sigma @ w)
        mrc = (sigma @ w) / port_sd
        rc = w * mrc
        return float(np.sum((rc - rc.mean()) ** 2))

    result = minimize(
        objective,
        np.ones(n) / n,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    return normalize_weights(result.x)


def min_tail_dependency(monthly: pd.DataFrame) -> np.ndarray:
    n = monthly.shape[1]

    def objective(w):
        w = normalize_weights(w)
        port = monthly.values @ w
        losses = -port
        thresh = np.quantile(losses, 0.95)
        return float(np.mean(losses[losses >= thresh]))

    result = minimize(
        objective,
        np.ones(n) / n,
        method="SLSQP",
        bounds=[(0.0, 0.4)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    return normalize_weights(result.x)


# -- Main ----------------------------------------------------------------------

def main() -> None:
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("Downloading price data...")
    close, adjusted = download_prices(TICKERS, START_DATE, END_DATE)
    print(f"Downloaded {len(close)} trading days for {len(TICKERS)} tickers.\n")

    returns = build_returns(close, adjusted)
    print("First 3 return rows per ticker from 2019:")
    print(
        returns[(returns["date"] >= "2019-01-01") & (returns["date"] <= "2019-12-31")]
        .groupby("symbol", group_keys=False)
        .head(3)[["date", "symbol", "total_ret", "log_ret"]]
        .to_string(index=False)
    )

    print("\nLast 3 return rows per ticker from 2024:")
    print(
        returns[(returns["date"] >= "2024-01-01") & (returns["date"] <= "2024-12-31")]
        .groupby("symbol", group_keys=False)
        .tail(3)[["date", "symbol", "total_ret", "log_ret"]]
        .to_string(index=False)
    )

    cum = cumulative_by_stock(returns)
    print("\nCumulative simple return (last date per stock):")
    print(cum.groupby("symbol").tail(1)[["symbol", "cum_simple"]].to_string(index=False))

    print("\nCumulative log return (last date per stock):")
    print(cum.groupby("symbol").tail(1)[["symbol", "cum_log"]].to_string(index=False))

    sector = sector_daily_returns(returns, SECTORS)
    print("\nSector cumulative return (last date per sector):")
    print(sector.groupby("sector").tail(1)[["sector", "cum_total"]].to_string(index=False))

    plt.figure(figsize=(10, 5))
    for name, group in sector.groupby("sector"):
        plt.plot(group["date"], group["cum_total"], label=name, linewidth=2)
    plt.title("Sector Cumulative Growth")
    plt.ylabel("Growth of $1")
    plt.xlabel("")
    plt.legend()
    plt.tight_layout()
    sector_plot_path = os.path.join(SAVE_DIR, "project_sector_growth.png")
    plt.savefig(sector_plot_path, dpi=150)
    plt.close()

    wide = (
        returns.pivot(index="date", columns="symbol", values="total_ret")
        .reindex(columns=TICKERS)
        .dropna()
    )

    risks = risk_table(wide)
    print("\nStock Risk Table:")
    print(risks.round(6).to_string(index=False))
    risks.to_csv(os.path.join(SAVE_DIR, "project_risk_table.csv"), index=False)

    cov_mat = wide.cov()
    cor_mat = wide.corr()
    print("\nCovariance Matrix:")
    print(cov_mat.round(6))
    print("\nCorrelation Matrix:")
    print(cor_mat.round(3))
    cov_mat.to_csv(os.path.join(SAVE_DIR, "project_covariance_matrix.csv"))
    cor_mat.to_csv(os.path.join(SAVE_DIR, "project_correlation_matrix.csv"))

    plt.figure(figsize=(7, 6))
    im = plt.imshow(cor_mat.values, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(TICKERS)), TICKERS, rotation=45, ha="right")
    plt.yticks(range(len(TICKERS)), TICKERS)
    for i in range(len(TICKERS)):
        for j in range(len(TICKERS)):
            plt.text(j, i, f"{cor_mat.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.title("Correlation Matrix")
    plt.tight_layout()
    corr_plot_path = os.path.join(SAVE_DIR, "project_correlation_matrix.png")
    plt.savefig(corr_plot_path, dpi=150)
    plt.close()

    ew_weights = np.ones(len(TICKERS)) / len(TICKERS)
    ew_port = static_weight_portfolio(wide, ew_weights)
    print("\nEW Portfolio (last 5 rows):")
    print(ew_port.tail(5).to_string(index=False))

    vw_weights = np.array([0.30, 0.25, 0.15, 0.10, 0.12, 0.08])
    vw_port = static_weight_portfolio(wide, vw_weights)
    print("\nVW Portfolio (last 5 rows):")
    print(vw_port.tail(5).to_string(index=False))

    ew_rets = ew_port["daily_ret"].values
    var_es = pd.DataFrame([{
        "VaR_gauss_95": gaussian_var(ew_rets),
        "VaR_hist_95": historical_var(ew_rets),
        "ES_gauss_95": gaussian_es(ew_rets),
        "ES_hist_95": historical_es(ew_rets),
    }])
    print("\nEW Portfolio VaR/ES:")
    print(var_es.round(6).to_string(index=False))
    var_es.to_csv(os.path.join(SAVE_DIR, "project_ew_var_es.csv"), index=False)

    plt.figure(figsize=(8, 4))
    plt.hist(ew_rets, bins=60, density=True, alpha=0.7, color="steelblue")
    plt.axvline(-var_es["VaR_hist_95"].iloc[0], color="red", linestyle="--", label="Historical VaR 95%")
    plt.title("EW Portfolio Return Density with Historical VaR")
    plt.xlabel("Daily Return")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    density_plot_path = os.path.join(SAVE_DIR, "project_ew_return_density.png")
    plt.savefig(density_plot_path, dpi=150)
    plt.close()

    monthly = monthly_returns(adjusted)
    mu_m = monthly.mean().values
    sigma_m = monthly.cov().values
    frontier = efficient_frontier(mu_m, sigma_m)

    min_idx = frontier["ann_sd"].idxmin()
    mvp_w = frontier.loc[min_idx, "weights"]
    mvp_ret = frontier.loc[min_idx, "ann_return"]
    mvp_sd = frontier.loc[min_idx, "ann_sd"]

    sharpe = (frontier["ann_return"] - RF_ANNUAL) / frontier["ann_sd"]
    tan_idx = sharpe.idxmax()
    tan_w = frontier.loc[tan_idx, "weights"]
    tan_ret = frontier.loc[tan_idx, "ann_return"]
    tan_sd = frontier.loc[tan_idx, "ann_sd"]

    print("\nMinimum Variance Portfolio:")
    print({"annual_return": round(mvp_ret, 4), "annual_sd": round(mvp_sd, 4)})
    print(dict(zip(TICKERS, np.round(mvp_w, 4))))

    print("\nTangency Portfolio:")
    print({
        "annual_return": round(tan_ret, 4),
        "annual_sd": round(tan_sd, 4),
        "sharpe": round(float(sharpe.loc[tan_idx]), 4),
    })
    print(dict(zip(TICKERS, np.round(tan_w, 4))))

    plt.figure(figsize=(8, 5))
    plt.plot(frontier["ann_sd"], frontier["ann_return"], color="blue", label="Efficient Frontier")
    plt.scatter([mvp_sd], [mvp_ret], color="red", s=60, label="MVP", zorder=3)
    plt.scatter([tan_sd], [tan_ret], color="darkgreen", s=60, label="Tangency", zorder=3)
    plt.title("Efficient Frontier")
    plt.xlabel("Annualized Volatility")
    plt.ylabel("Annualized Return")
    plt.legend()
    plt.tight_layout()
    frontier_plot_path = os.path.join(SAVE_DIR, "project_efficient_frontier.png")
    plt.savefig(frontier_plot_path, dpi=150)
    plt.close()

    mdp_w = most_diversified_portfolio(sigma_m)
    erc_w = equal_risk_contribution(sigma_m)
    mtd_w = min_tail_dependency(monthly)

    port_comp = pd.DataFrame({
        "asset": TICKERS,
        "GMVw": mvp_w,
        "MDPw": mdp_w,
        "MTDw": mtd_w,
        "ERCw": erc_w,
    })
    print("\nDiversified Portfolio Weights:")
    print(port_comp.round(4).to_string(index=False))
    port_comp.to_csv(os.path.join(SAVE_DIR, "project_diversified_weights.csv"), index=False)

    df_comp = pd.DataFrame([
        {"label": "MVP", **portfolio_stats_monthly(mvp_w, monthly)},
        {"label": "MDP", **portfolio_stats_monthly(mdp_w, monthly)},
        {"label": "MTD", **portfolio_stats_monthly(mtd_w, monthly)},
        {"label": "ERC", **portfolio_stats_monthly(erc_w, monthly)},
    ])
    print("\nDiversified Portfolio Stats:")
    print(df_comp.round(4).to_string(index=False))
    df_comp.to_csv(os.path.join(SAVE_DIR, "project_diversified_stats.csv"), index=False)

    plt.figure(figsize=(7, 5))
    plt.scatter(df_comp["ann_sd"], df_comp["ann_return"], s=70)
    for _, row in df_comp.iterrows():
        plt.annotate(row["label"], (row["ann_sd"], row["ann_return"]), textcoords="offset points", xytext=(6, 6))
    plt.title("Comparison of Diversified Portfolios")
    plt.xlabel("Annualized SD")
    plt.ylabel("Annualized Return")
    plt.tight_layout()
    div_plot_path = os.path.join(SAVE_DIR, "project_diversified_comparison.png")
    plt.savefig(div_plot_path, dpi=150)
    plt.close()

    print("\nSaved outputs to:", SAVE_DIR)
    print("--- SCRIPT FINISHED ---")


if __name__ == "__main__":
    main()
