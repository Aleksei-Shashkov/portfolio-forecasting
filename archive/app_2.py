import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from prophet import Prophet
import riskfolio as rp


# -----------------------------
# Data loading
# -----------------------------
def load_prices(tickers, start, end, freq):
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True)
    prices = raw["Close"].ffill()

    if freq == "Monthly":
        prices = prices.resample("M").last()
    elif freq == "Yearly":
        prices = prices.resample("Y").last()

    returns = prices.pct_change().dropna()
    return prices, returns


# -----------------------------
# Prophet forecasting (fixed version)
# -----------------------------
def forecast_prices_prophet(prices, horizon):
    forecasts = {}

    # Detect frequency
    freq = pd.infer_freq(prices.index)
    if freq is None:
        freq = "D"

    for col in prices.columns:
        df = prices[[col]].reset_index()
        df.columns = ["ds", "y"]

        model = Prophet(daily_seasonality=True)
        model.fit(df)

        # Create future with same frequency
        future = model.make_future_dataframe(periods=horizon, freq=freq)
        fcst = model.predict(future)

        f = fcst.set_index("ds")["yhat"].iloc[-horizon:]

        # Remove time component
        f.index = f.index.normalize()

        forecasts[col] = f

    return pd.DataFrame(forecasts)


# -----------------------------
# Data diagnostics
# -----------------------------
def diagnose_returns(returns, label=""):
    st.subheader(f"Data diagnostics: {label}")

    if returns is None or returns.empty:
        st.error("❌ Data is empty — optimization is not possible.")
        return

    nan_count = returns.isna().sum().sum()
    if nan_count > 0:
        st.warning(f"⚠️ Found {nan_count} NaN values. They will be removed.")
    else:
        st.success("✔ No missing values.")

    if len(returns) < 30:
        st.warning(
            f"⚠️ Very few data points ({len(returns)} rows). "
            "The covariance matrix may be degenerate."
        )

    corr = returns.corr()
    if (corr.abs() > 0.95).sum().sum() > len(returns.columns):
        st.warning("⚠️ Assets are highly correlated. Optimization may be unstable.")

    cov = returns.cov()
    eigvals = np.linalg.eigvals(cov)

    if np.any(eigvals <= 0):
        st.error("❌ Covariance matrix is not positive definite.")
    else:
        st.success("✔ Covariance matrix is positive definite.")


# -----------------------------
# Robust Riskfolio optimization
# -----------------------------
def optimize_portfolio(returns, rf=0.0):
    if returns is None or returns.empty:
        return None

    returns = returns.loc[:, returns.std() > 0]
    returns = returns.loc[:, (returns != returns.iloc[0]).any()]

    if returns.shape[1] < 2:
        st.warning("⚠ Less than two assets remain after cleaning — optimization is not possible.")
        return None

    port = rp.Portfolio(returns=returns)

    try:
        port.assets_stats(method_mu="hist", method_cov="ledoit")
        port.cov = rp.cov_fix(port.cov)

        weights = port.optimization(
            model="Classic",
            rm="MV",
            obj="Sharpe",
            rf=rf,
            l=0.05
        )

        return weights

    except Exception as e:
        st.error(f"❌ Optimization failed: {e}")
        return None


# -----------------------------
# Portfolio metrics
# -----------------------------
def portfolio_metrics(weights, returns, rf=0.0):
    if weights is None or returns is None or returns.empty:
        return np.nan, np.nan, np.nan, np.nan

    if hasattr(weights, "values"):
        w = weights.values.flatten()
        cols = list(weights.index)
    else:
        w = np.asarray(weights).flatten()
        cols = list(returns.columns[:len(w)])

    try:
        returns = returns[cols]
    except Exception:
        return np.nan, np.nan, np.nan, np.nan

    port_ret = returns @ w

    if port_ret.empty:
        return np.nan, np.nan, np.nan, np.nan

    mean_ret = port_ret.mean()
    vol = port_ret.std()
    sharpe = (mean_ret - rf) / vol if vol > 0 else np.nan

    downside = port_ret[port_ret < rf] - rf
    sortino_denom = np.sqrt((downside**2).mean()) if len(downside) > 0 else np.nan
    sortino = (mean_ret - rf) / sortino_denom if sortino_denom > 0 else np.nan

    return mean_ret, vol, sharpe, sortino


# -----------------------------
# Visualization: portfolio weight comparison
# -----------------------------
def plot_weights_comparison(w_hist, w_fore, w_real):
    st.subheader("Portfolio weight comparison")

    dfs = []

    if w_hist is not None:
        df_h = w_hist.copy()
        df_h.columns = ["Weight"]
        df_h["Portfolio"] = "Historical"
        dfs.append(df_h)

    if w_fore is not None:
        df_f = w_fore.copy()
        df_f.columns = ["Weight"]
        df_f["Portfolio"] = "Forecast-based"
        dfs.append(df_f)

    if w_real is not None:
        df_r = w_real.copy()
        df_r.columns = ["Weight"]
        df_r["Portfolio"] = "Realized optimal"
        dfs.append(df_r)

    if not dfs:
        st.write("No portfolios available for comparison.")
        return

    df_all = pd.concat(dfs).reset_index().rename(columns={"index": "Asset"})
    pivot = df_all.pivot(index="Asset", columns="Portfolio", values="Weight").fillna(0)

    st.bar_chart(pivot)


# -----------------------------
# Visualization: cumulative returns
# -----------------------------
def plot_cumulative_returns(future_returns, w_hist, w_fore, w_real, rf):
    st.subheader("Cumulative portfolio returns")

    curves = {}

    for name, w in [
        ("Historical", w_hist),
        ("Forecast-based", w_fore),
        ("Realized optimal", w_real)
    ]:
        if w is not None:
            wv = w.values.flatten()
            port_ret = future_returns @ wv
            curves[name] = (1 + port_ret).cumprod()

    if not curves:
        st.write("No portfolios available for return curve plotting.")
        return

    df_curves = pd.DataFrame(curves)
    st.line_chart(df_curves)


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Portfolio Forecasting & Optimization", layout="wide")

st.title("📈 Portfolio Forecasting & Optimization (Prophet + Riskfolio)")

st.sidebar.header("Settings")

tickers = st.sidebar.multiselect(
    "Select stocks",
    ["AAPL", "MSFT", "TSLA", "AMZN", "GOOG"],
    default=["AAPL", "MSFT", "TSLA", "AMZN", "GOOG"]
)

start = st.sidebar.date_input("Start date", value=pd.to_datetime("2005-01-01"))
end = st.sidebar.date_input("End date", value=pd.to_datetime("2025-12-31"))

freq = st.sidebar.selectbox("Frequency", ["Daily", "Monthly", "Yearly"])
horizon = st.sidebar.number_input("Forecast horizon (periods)", min_value=1, max_value=365, value=60)
rf = st.sidebar.number_input("Risk-free rate", min_value=0.0, max_value=0.1, value=0.02)


if st.button("Run analysis"):
    # 1. Data loading
    st.subheader("1. Data loading")
    prices, returns = load_prices(tickers, start, end, freq)

    st.write("Prices")
    st.line_chart(prices)
    st.write("Returns")
    st.line_chart(returns)

    # Train / Future split
    split_point = int(len(prices) * 0.8)
    train_prices = prices.iloc[:split_point]
    future_prices = prices.iloc[split_point:]

    train_returns = train_prices.pct_change().dropna()
    future_returns = future_prices.pct_change().dropna()

    # 2. Forecasting
    st.subheader("2. Price forecasting (Prophet)")
    forecast_prices = forecast_prices_prophet(train_prices, horizon)
    forecast_returns = forecast_prices.pct_change().dropna()

    st.write("Forecasted prices")
    st.line_chart(forecast_prices)
    st.write("Forecasted returns")
    st.line_chart(forecast_returns)

    # 3. Diagnostics
    st.subheader("3. Data diagnostics")
    col5, col6, col7 = st.columns(3)
    with col5:
        diagnose_returns(train_returns, "Historical returns")
    with col6:
        diagnose_returns(forecast_returns, "Forecasted returns")
    with col7:
        diagnose_returns(future_returns, "Realized returns")

    # 4. Optimization
    st.subheader("4. Portfolio optimization")

    w_hist = optimize_portfolio(train_returns, rf)
    w_fore = optimize_portfolio(forecast_returns, rf)
    w_real = optimize_portfolio(future_returns, rf)

    col8, col9, col10 = st.columns(3)
    with col8:
        st.write("Historical portfolio:")
        st.write(w_hist.T if w_hist is not None else "❌ Optimization failed")
    with col9:
        st.write("Forecast-based portfolio:")
        st.write(w_fore.T if w_fore is not None else "❌ Optimization failed")
    with col10:
        st.write("Realized optimal portfolio:")
        st.write(w_real.T if w_real is not None else "❌ Optimization failed")

    plot_weights_comparison(w_hist, w_fore, w_real)

    # 5. Metrics
    st.subheader("5. Portfolio metrics")

    metrics_hist = portfolio_metrics(w_hist, future_returns, rf)
    metrics_fore = portfolio_metrics(w_fore, future_returns, rf)
    metrics_real = portfolio_metrics(w_real, future_returns, rf)

    df_metrics = pd.DataFrame({
        "Historical": metrics_hist,
        "Forecast-based": metrics_fore,
        "Realized optimal": metrics_real
    }, index=["Return", "Volatility", "Sharpe", "Sortino"])

    st.table(df_metrics)

    # 6. Cumulative returns
    plot_cumulative_returns(future_returns, w_hist, w_fore, w_real, rf)