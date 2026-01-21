import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from prophet import Prophet
import riskfolio as rp


# -----------------------------
# Загрузка данных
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
# Прогнозирование Prophet
# -----------------------------
def forecast_prices_prophet(prices, horizon):
    forecasts = {}

    for col in prices.columns:
        df = prices[[col]].reset_index()
        df.columns = ["ds", "y"]

        model = Prophet(daily_seasonality=True)
        model.fit(df)

        future = model.make_future_dataframe(periods=horizon)
        fcst = model.predict(future)

        forecasts[col] = fcst.set_index("ds")["yhat"].iloc[-horizon:]

    return pd.DataFrame(forecasts)


# -----------------------------
# Диагностика данных
# -----------------------------
def diagnose_returns(returns, label=""):
    st.subheader(f"Диагностика данных: {label}")

    # 1. Проверка пустоты
    if returns is None or returns.empty:
        st.error("❌ Данные пустые — оптимизация невозможна.")
        return

    # 2. Проверка NaN
    nan_count = returns.isna().sum().sum()
    if nan_count > 0:
        st.warning(f"⚠️ Найдено {nan_count} NaN значений. Они будут удалены.")
    else:
        st.success("✔ Нет пропусков в данных.")

    # 3. Проверка размера выборки
    if len(returns) < 30:
        st.warning(
            f"⚠️ Очень мало данных ({len(returns)} строк). "
            "Ковариационная матрица может быть вырожденной."
        )

    # 4. Проверка корреляций
    corr = returns.corr()
    if (corr.abs() > 0.95).sum().sum() > len(returns.columns):
        st.warning(
            "⚠️ Активы сильно коррелированы. "
            "Оптимизация может не найти решение."
        )

    # 5. Проверка ковариации
    cov = returns.cov()
    eigvals = np.linalg.eigvals(cov)

    if np.any(eigvals <= 0):
        st.error("❌ Ковариационная матрица не является положительно определённой.")
    else:
        st.success("✔ Ковариационная матрица положительно определённая.")


# -----------------------------
# Оптимизация Riskfolio
# -----------------------------
def optimize_portfolio(returns, rf=0.0):
    if returns is None or returns.empty:
        return None

    returns = returns.dropna()
    returns = returns.loc[:, (returns != 0).any(axis=0)]

    port = rp.Portfolio(returns=returns)

    try:
        # Ledoit-Wolf делает ковариацию положительно определённой
        port.assets_stats(method_mu="hist", method_cov="ledoit")
        weights = port.optimization(
            model="Classic",
            rm="MV",
            obj="Sharpe",
            rf=rf,
            l=0
        )
        return weights
    except Exception as e:
        st.error(f"❌ Оптимизация не удалась: {e}")
        return None


# -----------------------------
# Метрики портфеля
# -----------------------------
def portfolio_metrics(weights, returns, rf=0.0):
    port_ret = returns @ weights
    mean_ret = port_ret.mean()
    vol = port_ret.std()

    downside = port_ret[port_ret < rf] - rf
    sortino_denom = np.sqrt((downside**2).mean()) if len(downside) > 0 else np.nan

    sharpe = (mean_ret - rf) / vol if vol > 0 else np.nan
    sortino = (mean_ret - rf) / sortino_denom if sortino_denom > 0 else np.nan

    return mean_ret, vol, sharpe, sortino


# -----------------------------
# Streamlit UI
# -----------------------------
st.title("📈 Portfolio Forecasting & Optimization (Prophet Version)")

st.sidebar.header("Параметры")

tickers = st.sidebar.multiselect(
    "Выберите акции",
    ["AAPL", "MSFT", "TSLA", "AMZN", "GOOG"],
    default=["AAPL", "MSFT", "TSLA", "AMZN", "GOOG"]
)

start = st.sidebar.date_input("Дата начала", value=pd.to_datetime("2005-01-01"))
end = st.sidebar.date_input("Дата окончания", value=pd.to_datetime("2025-12-31"))

freq = st.sidebar.selectbox("Частота", ["Daily", "Monthly", "Yearly"])
horizon = st.sidebar.number_input("Горизонт прогноза", min_value=5, max_value=365, value=60)

rf = st.sidebar.number_input("Безрисковая ставка", min_value=0.0, max_value=0.1, value=0.02)


if st.button("Запустить анализ"):
    st.subheader("1. Загрузка данных")
    prices, returns = load_prices(tickers, start, end, freq)
    st.line_chart(prices)

    # Train / Future split
    split_point = int(len(prices) * 0.8)
    train_prices = prices.iloc[:split_point]
    future_prices = prices.iloc[split_point:]

    train_returns = train_prices.pct_change().dropna()
    future_returns = future_prices.pct_change().dropna()

    st.subheader("2. Прогнозирование цен (Prophet)")
    forecast_prices = forecast_prices_prophet(train_prices, horizon)
    forecast_returns = forecast_prices.pct_change().dropna()
    st.line_chart(forecast_prices)

    st.subheader("3. Диагностика данных")
    diagnose_returns(train_returns, "Исторические доходности")
    diagnose_returns(forecast_returns, "Прогнозные доходности")
    diagnose_returns(future_returns, "Реализованные доходности")

    st.subheader("3. Оптимизация портфелей")

    w_hist = optimize_portfolio(train_returns, rf)
    w_fore = optimize_portfolio(forecast_returns, rf)
    w_real = optimize_portfolio(future_returns, rf)

    st.write("Исторический портфель:")
    if w_hist is None:
        st.error("❌ Исторический портфель не удалось оптимизировать.")
    else:
        st.write(w_hist.T)

    st.write("Прогнозный портфель:")
    if w_fore is None:
        st.error("❌ Прогнозный портфель не удалось оптимизировать.")
    else:
        st.write(w_fore.T)

    st.write("Реализованный оптимальный портфель:")
    if w_real is None:
        st.error("❌ Реализованный портфель не удалось оптимизировать.")
    else:
        st.write(w_real.T)

    st.subheader("4. Метрики портфелей")

    # Проверка перед вызовом метрик
    if w_hist is None:
        metrics_hist = ("N/A", "N/A", "N/A", "N/A")
    else:
        metrics_hist = portfolio_metrics(w_hist.values.flatten(), future_returns, rf)

    if w_fore is None:
        metrics_fore = ("N/A", "N/A", "N/A", "N/A")
    else:
        metrics_fore = portfolio_metrics(w_fore.values.flatten(), future_returns, rf)

    if w_real is None:
        metrics_real = ("N/A", "N/A", "N/A", "N/A")
    else:
        metrics_real = portfolio_metrics(w_real.values.flatten(), future_returns, rf)

    df_metrics = pd.DataFrame({
        "Historical": metrics_hist,
        "Forecast-based": metrics_fore,
        "Realized optimal": metrics_real
    }, index=["Return", "Volatility", "Sharpe", "Sortino"])

    st.table(df_metrics)