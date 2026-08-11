# ===================== PROJECT ANALYSIS SCRIPT =====================
# Project: Portfolio Analysis (6 stocks, 3 sectors)
# Author: SANIKA NAIK
# Purpose: Clean, reproducible portfolio analysis script for GitHub
# Notes:
#   - Downloads price data directly from Yahoo Finance
#   - Computes returns, sector analysis, risk metrics, portfolios, VaR/ES,
#     efficient frontier, and diversified portfolios
#   - Avoids hard-coded performance values

# ===================== 0) PACKAGE SETUP =====================
required_pkgs <- c(
  "tidyverse", "tidyquant", "xts", "PerformanceAnalytics",
  "quadprog", "nloptr", "DEoptim", "ggrepel", "ggcorrplot"
)

missing_pkgs <- required_pkgs[!sapply(required_pkgs, requireNamespace, quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  stop(
    paste0(
      "Please install missing packages first:\ninstall.packages(c(",
      paste(sprintf('"%s"', missing_pkgs), collapse = ", "),
      "))"
    )
  )
}

suppressPackageStartupMessages({
  library(tidyverse)
  library(tidyquant)
  library(xts)
  library(PerformanceAnalytics)
  library(quadprog)
  library(nloptr)
  library(DEoptim)
  library(ggrepel)
  library(ggcorrplot)
})

# ===================== 1) DEFINE VARIABLES =====================
TICKERS <- c("MSFT", "NVDA", "BAC", "C", "ABBV", "PFE")
SECTORS <- tibble(
  symbol = c("MSFT", "NVDA", "BAC", "C", "ABBV", "PFE"),
  sector = c("Technology", "Technology", "Financials", "Financials", "Healthcare", "Healthcare")
)

start_date <- as.Date("2019-01-01")
end_date   <- as.Date("2024-12-31")
trading_days <- 252
rf_annual <- 0.02
rf_monthly <- (1 + rf_annual)^(1/12) - 1

# ===================== 2) DOWNLOAD PRICE DATA =====================
prices <- tidyquant::tq_get(
  TICKERS,
  from = start_date,
  to = end_date,
  get = "stock.prices"
) %>%
  select(symbol, date, open, high, low, close, adjusted, volume) %>%
  arrange(symbol, date)

if (nrow(prices) == 0) {
  stop("No price data was downloaded. Check internet access or ticker symbols.")
}

cat("\nFirst 2 rows per ticker from downloaded price data:\n")
print(prices %>% group_by(symbol) %>% slice_head(n = 2) %>% ungroup())

# ===================== 3) RETURNS =====================
returns_df <- prices %>%
  group_by(symbol) %>%
  arrange(date, .by_group = TRUE) %>%
  mutate(
    price_ret = close / lag(close) - 1,
    total_ret = adjusted / lag(adjusted) - 1,
    log_ret   = log(adjusted / lag(adjusted))
  ) %>%
  ungroup() %>%
  filter(!is.na(total_ret))

cat("\nFirst 3 rows per ticker from 2019:\n")
print(
  returns_df %>%
    filter(date >= as.Date("2019-01-01"), date <= as.Date("2019-12-31")) %>%
    group_by(symbol) %>%
    slice_head(n = 3) %>%
    ungroup()
)

cat("\nLast 3 rows per ticker from 2024:\n")
print(
  returns_df %>%
    filter(date >= as.Date("2024-01-01"), date <= as.Date("2024-12-31")) %>%
    group_by(symbol) %>%
    slice_tail(n = 3) %>%
    ungroup()
)

# ===================== 4) CUMULATIVE RETURNS =====================
cum_by_stock <- returns_df %>%
  group_by(symbol) %>%
  mutate(
    cum_simple = cumprod(1 + total_ret),
    cum_log    = exp(cumsum(log_ret))
  ) %>%
  ungroup()

cat("\nCumulative simple return (last date per stock):\n")
print(cum_by_stock %>% group_by(symbol) %>% slice_tail(n = 1) %>% select(symbol, cum_simple))

cat("\nCumulative log return (last date per stock):\n")
print(cum_by_stock %>% group_by(symbol) %>% slice_tail(n = 1) %>% select(symbol, cum_log))

# ===================== 5) SECTOR AGGREGATION =====================
sector_daily <- returns_df %>%
  left_join(SECTORS, by = "symbol") %>%
  group_by(date, sector) %>%
  summarize(
    ret_total = mean(total_ret, na.rm = TRUE),
    ret_log   = mean(log_ret, na.rm = TRUE),
    .groups   = "drop"
  ) %>%
  group_by(sector) %>%
  mutate(
    cum_total = cumprod(1 + ret_total),
    cum_log   = exp(cumsum(ret_log))
  ) %>%
  ungroup()

cat("\nSector cumulative return (last date per sector):\n")
print(sector_daily %>% group_by(sector) %>% slice_tail(n = 1) %>% select(sector, cum_total))

p_sector <- ggplot(sector_daily, aes(x = date, y = cum_total, color = sector)) +
  geom_line(linewidth = 1) +
  labs(title = "Sector Cumulative Growth", y = "Growth of $1", x = NULL) +
  theme_minimal()
print(p_sector)

# ===================== 6) RISK METRICS =====================
wide_returns <- returns_df %>%
  select(date, symbol, total_ret) %>%
  pivot_wider(names_from = symbol, values_from = total_ret) %>%
  drop_na()

ret_mat <- wide_returns %>% select(all_of(TICKERS)) %>% as.matrix()
rownames(ret_mat) <- as.character(wide_returns$date)

var_daily <- apply(ret_mat, 2, var, na.rm = TRUE)
sd_daily  <- apply(ret_mat, 2, sd, na.rm = TRUE)
ann_return <- apply(1 + ret_mat, 2, prod, na.rm = TRUE)^(trading_days / nrow(ret_mat)) - 1
ann_sd <- sd_daily * sqrt(trading_days)

risk_table <- tibble(
  symbol     = TICKERS,
  mean_daily = colMeans(ret_mat, na.rm = TRUE),
  var_daily  = var_daily,
  sd_daily   = sd_daily,
  ann_return = ann_return,
  ann_sd     = ann_sd
)

cat("\nStock Risk Table:\n")
print(risk_table)

cov_mat <- cov(ret_mat, use = "pairwise.complete.obs")
cor_mat <- cor(ret_mat, use = "pairwise.complete.obs")

cat("\nCovariance Matrix:\n")
print(round(cov_mat, 6))

cat("\nCorrelation Matrix:\n")
print(round(cor_mat, 3))

p_corr <- ggcorrplot::ggcorrplot(cor_mat, lab = TRUE) +
  labs(title = "Correlation Matrix") +
  theme_minimal()
print(p_corr)

# ===================== 7) PORTFOLIO CONSTRUCTION =====================
compute_static_weight_portfolio <- function(ret_df, tickers, weights) {
  stopifnot(length(tickers) == length(weights))
  weights <- weights / sum(weights)

  ret_xts <- xts::xts(ret_df %>% select(all_of(tickers)), order.by = as.Date(ret_df$date))
  ret_matrix <- coredata(ret_xts)
  ret_matrix[is.na(ret_matrix)] <- 0

  daily_ret <- as.numeric(ret_matrix %*% weights)
  port_value <- cumprod(1 + daily_ret)

  tibble(
    date = zoo::index(ret_xts),
    daily_ret = daily_ret,
    port_value = port_value
  )
}

ew_weights <- rep(1 / length(TICKERS), length(TICKERS))
ew_port <- compute_static_weight_portfolio(wide_returns, TICKERS, ew_weights)

cat("\nEW Portfolio (last 5 rows):\n")
print(tail(ew_port, 5))

vw_fixed_weights <- c(0.30, 0.25, 0.15, 0.10, 0.12, 0.08)
vw_fixed_weights <- vw_fixed_weights / sum(vw_fixed_weights)
vw_port <- compute_static_weight_portfolio(wide_returns, TICKERS, vw_fixed_weights)

cat("\nVW Portfolio (last 5 rows):\n")
print(tail(vw_port, 5))

# ===================== 8) VAR & ES =====================
ew_xts <- xts::xts(ew_port$daily_ret, order.by = as.Date(ew_port$date))
colnames(ew_xts) <- "EW"

calc_gaussian_var <- function(returns, p = 0.95) {
  mu <- mean(returns, na.rm = TRUE)
  sigma <- sd(returns, na.rm = TRUE)
  alpha <- 1 - p
  z <- qnorm(alpha)
  -(mu + sigma * z)
}

calc_gaussian_es <- function(returns, p = 0.95) {
  mu <- mean(returns, na.rm = TRUE)
  sigma <- sd(returns, na.rm = TRUE)
  alpha <- 1 - p
  z <- qnorm(alpha)
  -mu + sigma * dnorm(z) / alpha
}

VaR_hist_95  <- as.numeric(PerformanceAnalytics::VaR(ew_xts, p = 0.95, method = "historical"))
VaR_gauss_95 <- calc_gaussian_var(coredata(ew_xts), p = 0.95)
ES_hist_95   <- as.numeric(PerformanceAnalytics::ES(ew_xts, p = 0.95, method = "historical"))
ES_gauss_95  <- calc_gaussian_es(coredata(ew_xts), p = 0.95)

cat("\nEW Portfolio VaR/ES:\n")
print(tibble(
  VaR_gauss_95 = VaR_gauss_95,
  VaR_hist_95  = VaR_hist_95,
  ES_gauss_95  = ES_gauss_95,
  ES_hist_95   = ES_hist_95
))

p_density <- ggplot(ew_port, aes(x = daily_ret)) +
  geom_density() +
  geom_vline(xintercept = -VaR_hist_95, linetype = "dashed", color = "red") +
  labs(title = "EW Portfolio Return Density with Historical VaR", x = "Daily Return", y = "Density") +
  theme_minimal()
print(p_density)

# ===================== 9) EFFICIENT FRONTIER =====================
monthly_wide <- prices %>%
  group_by(symbol) %>%
  tq_transmute(
    select = adjusted,
    mutate_fun = periodReturn,
    period = "monthly",
    type = "arithmetic",
    col_rename = "monthly_return"
  ) %>%
  pivot_wider(names_from = symbol, values_from = monthly_return) %>%
  drop_na()

R_monthly <- xts::xts(
  as.matrix(monthly_wide %>% select(all_of(TICKERS))),
  order.by = monthly_wide$date
)

mu_monthly <- colMeans(R_monthly)
Sigma_monthly <- cov(R_monthly)

n <- length(TICKERS)
Dmat <- 2 * Sigma_monthly
dvec <- rep(0, n)
tgt_rets <- seq(min(mu_monthly) * 0.9, max(mu_monthly) * 1.1, length.out = 50)
Amat_base <- cbind(rep(1, n), mu_monthly, diag(n))

frontier_results <- map_dfr(tgt_rets, function(target_ret) {
  bvec <- c(1, target_ret, rep(0, n))
  sol <- tryCatch(
    solve.QP(Dmat + 1e-8 * diag(n), dvec, Amat_base, bvec = bvec, meq = 2),
    error = function(e) NULL
  )

  if (is.null(sol)) return(NULL)

  w <- sol$solution
  w[w < 1e-8] <- 0
  w <- w / sum(w)

  tibble(
    tgt_return = target_ret,
    tgt_sd = sqrt(as.numeric(t(w) %*% Sigma_monthly %*% w)),
    weights = list(w)
  )
})

frontier_qp <- frontier_results %>%
  mutate(
    ann_return = (1 + tgt_return)^12 - 1,
    ann_sd = tgt_sd * sqrt(12)
  )

if (nrow(frontier_qp) == 0) {
  stop("Efficient frontier optimization failed for all target returns.")
}

min_idx <- which.min(frontier_qp$ann_sd)
MVP_weights_qp <- frontier_qp$weights[[min_idx]]
MVP_qp_return  <- frontier_qp$ann_return[min_idx]
MVP_qp_sd      <- frontier_qp$ann_sd[min_idx]

sharpe_vals <- (frontier_qp$ann_return - rf_annual) / frontier_qp$ann_sd
tan_idx <- which.max(sharpe_vals)
TAN_weights_qp <- frontier_qp$weights[[tan_idx]]
TAN_qp_return  <- frontier_qp$ann_return[tan_idx]
TAN_qp_sd      <- frontier_qp$ann_sd[tan_idx]

cat("\nMinimum Variance Portfolio:\n")
print(c(annual_return = MVP_qp_return, annual_sd = MVP_qp_sd))
print(round(MVP_weights_qp, 4))

cat("\nTangency Portfolio:\n")
print(c(annual_return = TAN_qp_return, annual_sd = TAN_qp_sd, sharpe = sharpe_vals[tan_idx]))
print(round(TAN_weights_qp, 4))

p_ef <- ggplot(frontier_qp, aes(x = ann_sd, y = ann_return)) +
  geom_line(color = "blue") +
  annotate("point", x = MVP_qp_sd, y = MVP_qp_return, color = "red", size = 3) +
  annotate("point", x = TAN_qp_sd, y = TAN_qp_return, color = "darkgreen", size = 3) +
  labs(title = "Efficient Frontier", x = "Annualized Volatility", y = "Annualized Return") +
  theme_minimal()
print(p_ef)

# ===================== 10) DIVERSIFIED PORTFOLIOS =====================
portfolio_stats_monthly <- function(w, R_monthly) {
  w <- pmax(w, 0)
  w <- w / sum(w)
  port_returns <- as.numeric(R_monthly %*% w)
  ann_return <- (prod(1 + port_returns)^(12 / length(port_returns))) - 1
  ann_sd <- sd(port_returns) * sqrt(12)
  c(ann_return = ann_return, ann_sd = ann_sd)
}

sigma_vec <- sqrt(diag(Sigma_monthly))

dr_obj <- function(w, sigma_vec, Sigma) {
  w <- pmax(w, 0)
  w <- w / sum(w)
  -sum(w * sigma_vec) / sqrt(as.numeric(t(w) %*% Sigma %*% w))
}

res_mdp <- nloptr::nloptr(
  x0 = rep(1 / n, n),
  eval_f = function(w) dr_obj(w, sigma_vec, Sigma_monthly),
  lb = rep(0, n),
  ub = rep(1, n),
  eval_g_eq = function(w) sum(w) - 1,
  opts = list(algorithm = "NLOPT_LN_COBYLA", xtol_rel = 1e-6, maxeval = 2000)
)
mdp_w <- pmax(res_mdp$solution, 0)
mdp_w <- mdp_w / sum(mdp_w)

erc_obj <- function(w, Sigma) {
  w <- pmax(w, 0)
  w <- w / sum(w)
  port_sd <- sqrt(as.numeric(t(w) %*% Sigma %*% w))
  mrc <- (Sigma %*% w) / port_sd
  rc <- w * as.numeric(mrc)
  sum((rc - mean(rc))^2)
}

set.seed(123)
de_res <- DEoptim::DEoptim(
  fn = function(w) erc_obj(w, Sigma_monthly),
  lower = rep(0, n),
  upper = rep(1, n),
  control = DEoptim::DEoptim.control(NP = 80, itermax = 300, trace = FALSE)
)
erc_w <- pmax(de_res$optim$bestmem, 0)
erc_w <- erc_w / sum(erc_w)

calc_port_monthly_es95 <- function(w, R_monthly) {
  w <- pmax(w, 0)
  w <- w / sum(w)
  port_returns <- as.numeric(R_monthly %*% w)
  pnl_losses <- -port_returns
  thresh <- quantile(pnl_losses, 0.95, na.rm = TRUE)
  mean(pnl_losses[pnl_losses >= thresh], na.rm = TRUE)
}

set.seed(234)
de_tail <- DEoptim::DEoptim(
  fn = function(w) calc_port_monthly_es95(w, R_monthly),
  lower = rep(0, n),
  upper = rep(0.4, n),
  control = DEoptim::DEoptim.control(NP = 80, itermax = 300, trace = FALSE)
)
mtd_w <- pmax(de_tail$optim$bestmem, 0)
mtd_w <- mtd_w / sum(mtd_w)

port_comp <- tibble(
  asset = TICKERS,
  GMVw = MVP_weights_qp,
  MDPw = mdp_w,
  MTDw = mtd_w,
  ERCw = erc_w
)

cat("\nDiversified Portfolio Weights:\n")
print(port_comp %>% mutate(across(where(is.numeric), ~ round(.x, 4))))

mvp_stats <- portfolio_stats_monthly(MVP_weights_qp, R_monthly)
mdp_stats <- portfolio_stats_monthly(mdp_w, R_monthly)
mtd_stats <- portfolio_stats_monthly(mtd_w, R_monthly)
erc_stats <- portfolio_stats_monthly(erc_w, R_monthly)

df_comp <- tibble(
  label = c("MVP", "MDP", "MTD", "ERC"),
  ann_return = c(mvp_stats["ann_return"], mdp_stats["ann_return"], mtd_stats["ann_return"], erc_stats["ann_return"]),
  ann_sd = c(mvp_stats["ann_sd"], mdp_stats["ann_sd"], mtd_stats["ann_sd"], erc_stats["ann_sd"])
)

p_div <- ggplot(df_comp, aes(x = ann_sd, y = ann_return, label = label)) +
  geom_point(size = 3) +
  geom_text_repel() +
  labs(title = "Comparison of Diversified Portfolios", x = "Annualized SD", y = "Annualized Return") +
  theme_minimal()
print(p_div)

cat("\n--- SCRIPT FINISHED: All tables printed, plots displayed ---\n")