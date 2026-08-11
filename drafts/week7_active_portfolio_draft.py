import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

# -------------------------
# CONFIG
# -------------------------
STOCKS = ["MSFT","NVDA","AVGO","BAC","BRO","LMT","ABBV","WMT","CEG","XOM"]
START = "2020-01-01"
END = "2024-12-31"
LAMBDA = 5

# -------------------------
# DATA
# -------------------------
prices = yf.download(STOCKS, start=START, end=END)["Close"]
returns = prices.pct_change().dropna()

mu = returns.mean().values
Sigma = returns.cov().values
n = len(STOCKS)

# -------------------------
# BENCHMARK (equal weight OR your file)
# -------------------------
w_b = np.ones(n) / n   # you can replace with sp500_weights.csv

# -------------------------
# OBJECTIVE (ACTIVE)
# -------------------------
def objective(w):
    active = w - w_b
    return -(active @ mu - (LAMBDA/2)*active @ Sigma @ active)

# -------------------------
# CONSTRAINTS
# -------------------------
constraints = [{"type":"eq","fun":lambda w: np.sum(w)-1}]
bounds = [(0,1)]*n

# -------------------------
# SOLVE
# -------------------------
w0 = w_b.copy()

res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints)

w_opt = res.x

# -------------------------
# OUTPUT
# -------------------------
print("\nOptimal Active Portfolio\n")
for i in range(n):
    print(f"{STOCKS[i]}  Weight: {w_opt[i]:.4f}  Active: {w_opt[i]-w_b[i]:.4f}")

tracking_error = np.sqrt((w_opt-w_b) @ Sigma @ (w_opt-w_b))
print(f"\nTracking Error: {tracking_error:.4f}")