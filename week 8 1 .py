import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.decomposition import PCA
from scipy.optimize import minimize

# -------------------------
# CONFIG
# -------------------------
STOCKS = ["MSFT","NVDA","AVGO","BAC","BRO","LMT","ABBV","WMT","CEG","XOM"]
START = "2020-01-01"
END = "2024-12-31"
LAMBDA = 5
K = 3   # number of PCA factors

# -------------------------
# DATA
# -------------------------
prices = yf.download(STOCKS, start=START, end=END)["Close"]
returns = prices.pct_change().dropna()

mu = returns.mean().values
Sigma = returns.cov().values
n = len(STOCKS)

# -------------------------
# PCA
# -------------------------
pca = PCA(n_components=K)
pca.fit(returns)

V = pca.components_.T
Lambda = np.diag(pca.explained_variance_)

# Factor covariance
Sigma_factor = V @ Lambda @ V.T

# Idiosyncratic variance
residual = returns - pca.inverse_transform(pca.transform(returns))
D = np.diag(np.var(residual, axis=0))

# Final covariance
Sigma_pca = Sigma_factor + D

# -------------------------
# MARKOWITZ WITH PCA
# -------------------------
def objective(w):
    return -(w @ mu - (LAMBDA/2)*w @ Sigma_pca @ w)

constraints = [{"type":"eq","fun":lambda w: np.sum(w)-1}]
bounds = [(0,1)]*n

w0 = np.ones(n)/n

res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=constraints)

w_opt = res.x

# -------------------------
# OUTPUT
# -------------------------
print("\nOptimal Portfolio using PCA Covariance\n")
for i in range(n):
    print(f"{STOCKS[i]}  Weight: {w_opt[i]:.4f}")

vol = np.sqrt(w_opt @ Sigma_pca @ w_opt)
ret = mu @ w_opt

print(f"\nReturn: {ret:.4f}")
print(f"Volatility: {vol:.4f}")