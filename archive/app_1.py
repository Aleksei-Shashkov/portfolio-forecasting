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

    if returns is None or returns.empty:
        st.error("❌ Данные пустые — оптимизация невозможна.")
        return

    nan_count = returns.isna().sum().sum()
    if nan_count > 0:
        st.warning(f"⚠️ Найдено {nan_count} NaN значений. Они будут удалены.")
    else:
        st.success("✔ Нет пропусков в данных.")

    if len(returns) < 30:
        st.warning(
            f"⚠️ Очень мало данных ({len(returns)} строк). "
            "Ковариационная матрица может быть вырожденной."
        )

    corr = returns.corr()
    if (corr.abs() > 0.95).sum().sum() > len(returns.columns):
        st.warning(
            "⚠️ Активы сильно коррелированы. "
            "Оптимизация может быть нестабильной."
        )

    cov = returns.cov()
    eigvals = np.linalg.eigvals(cov)

    if np.any(eigvals <= 0):
        st.error("❌ Ковариационная матрица не является положительно определённой.")
    else:
        st.success("✔ Ковариационная матрица положительно определённая.")


# -----------------------------
# Устойчивая оптимизация Riskfolio
# -----------------------------
def optimize_portfolio(returns, rf=0.0):
    if returns is None or returns.empty:
        return None

    # Удаляем активы с нулевой дисперсией
    returns = returns.loc[:, returns.std() > 0]

    # Удаляем активы с константными рядами
    returns = returns.loc[:, (returns != returns.iloc[0]).any()]

    if returns.shape[1] < 2:
        st.warning("⚠ После очистки осталось меньше двух активов — оптимизация невозможна.")
        return None

    port = rp.Portfolio(returns=returns)

    try:
        port.assets_stats(method_mu="hist", method_cov="ledoit")

        # Принудительно делаем ковариационную матрицу PD
        port.cov = rp.cov_fix(port.cov)

        weights = port.optimization(
            model="Classic",
            rm="MV",
            obj="Sharpe",
            rf=rf,
            l=0.05  # небольшая регуляризация
        )

        return weights

    except Exception as e:
        st.error(f"❌ Оптимизация не удалась: {e}")
        return None


# -----------------------------
# Метрики портфеля
# -----------------------------
def portfolio_metrics(weights, returns, rf=0.0):
    if weights is None or returns is None or returns.empty:
        return np.nan, np.nan, np.nan, np.nan

    if hasattr(weights, "values"):  # DataFrame от Riskfolio
        w = weights.values.flatten()
        cols = list(weights.index)
    else:
        w = np.asarray(weights).flatten()
        cols = list(returns.columns[:len(w)])

    if returns.shape[1] != len(w):
        # Попробуем подогнать по колонкам, если это DataFrame от Riskfolio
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
# Вспомогательные функции визуализации
# -----------------------------
def plot_weights_comparison(w_hist, w_fore, w_real):
    st.subheader("Сравнение весов портфелей")

    dfs = []
    labels = []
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
        st.write("Нет доступных портфелей для сравнения.")
        return

    df_all = pd.concat(dfs)
    df_all = df_all.reset_index().rename(columns={"index": "Asset"})

    pivot = df_all.pivot(index="Asset", columns="Portfolio", values="Weight").fillna(0)
    st.bar_chart(pivot)


def plot_cumulative_returns(future_returns, w_hist, w_fore, w_real, rf):
    st.subheader("Кумулятивная доходность портфелей на реализованных данных")

    curves = {}

    if w_hist is not None:
        m, v, s, so = portfolio_metrics(w_hist, future_returns, rf)
        w = w_hist.values.flatten()
        port_ret = future_returns @ w
        curves["Historical"] = (1 + port_ret).cumprod()

    if w_fore is not None:
        m, v, s, so = portfolio_metrics(w_fore, future_returns, rf)
        w = w_fore.values.flatten()
        port_ret = future_returns @ w
        curves["Forecast-based"] = (1 + port_ret).cumprod()

    if w_real is not None:
        m, v, s, so = portfolio_metrics(w_real, future_returns, rf)
        w = w_real.values.flatten()
        port_ret = future_returns @ w
        curves["Realized optimal"] = (1 + port_ret).cumprod()

    if not curves:
        st.write("Нет портфелей для построения кривых доходности.")
        return

    df_curves = pd.DataFrame(curves)
    st.line_chart(df_curves)


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Portfolio Forecasting & Optimization", layout="wide")

st.title("📈 Portfolio Forecasting & Optimization (Prophet + Riskfolio)")

st.sidebar.header("Параметры")

tickers = st.sidebar.multiselect(
    "Выберите акции",
    ["AAPL", "MSFT", "TSLA", "AMZN", "GOOG"],
    default=["AAPL", "MSFT", "TSLA", "AMZN", "GOOG"]
)

start = st.sidebar.date_input("Дата начала", value=pd.to_datetime("2005-01-01"))
end = st.sidebar.date_input("Дата окончания", value=pd.to_datetime("2025-12-31"))

freq = st.sidebar.selectbox("Частота", ["Daily", "Monthly", "Yearly"])
horizon = st.sidebar.number_input("Горизонт прогноза (дней)", min_value=5, max_value=365, value=60)
rf = st.sidebar.number_input("Безрисковая ставка", min_value=0.0, max_value=0.1, value=0.02)


if st.button("Запустить анализ"):
    # 1. Загрузка данных
    st.subheader("1. Загрузка данных")
    prices, returns = load_prices(tickers, start, end, freq)

    col1, col2 = st.columns(2)
    with col1:
        st.write("Цены")
        st.line_chart(prices)
    with col2:
        st.write("Доходности")
        st.line_chart(returns)

    # Разделение на train / future
    split_point = int(len(prices) * 0.8)
    train_prices = prices.iloc[:split_point]
    future_prices = prices.iloc[split_point:]

    train_returns = train_prices.pct_change().dropna()
    future_returns = future_prices.pct_change().dropna()

    # 2. Прогнозирование цен
    st.subheader("2. Прогнозирование цен (Prophet)")
    forecast_prices = forecast_prices_prophet(train_prices, horizon)
    forecast_returns = forecast_prices.pct_change().dropna()

    col3, col4 = st.columns(2)
    with col3:
        st.write("Прогнозируемые цены")
        st.line_chart(forecast_prices)
    with col4:
        st.write("Прогнозируемые доходности")
        st.line_chart(forecast_returns)

    # 3. Диагностика данных
    st.subheader("3. Диагностика данных")
    col5, col6, col7 = st.columns(3)
    with col5:
        diagnose_returns(train_returns, "Исторические доходности")
    with col6:
        diagnose_returns(forecast_returns, "Прогнозные доходности")
    with col7:
        diagnose_returns(future_returns, "Реализованные доходности")

    # 4. Оптимизация портфелей
    st.subheader("4. Оптимизация портфелей")

    w_hist = optimize_portfolio(train_returns, rf)
    w_fore = optimize_portfolio(forecast_returns, rf)
    w_real = optimize_portfolio(future_returns, rf)

    col8, col9, col10 = st.columns(3)
    with col8:
        st.write("Исторический портфель:")
        st.write(w_hist.T if w_hist is not None else "❌ Не удалось оптимизировать")
    with col9:
        st.write("Прогнозный портфель:")
        st.write(w_fore.T if w_fore is not None else "❌ Не удалось оптимизировать")
    with col10:
        st.write("Реализованный оптимальный портфель:")
        st.write(w_real.T if w_real is not None else "❌ Не удалось оптимизировать")

    # Визуализация сравнения весов
    plot_weights_comparison(w_hist, w_fore, w_real)

    # 5. Метрики портфелей
    st.subheader("5. Метрики портфелей (на реализованных доходностях)")

    metrics_hist = portfolio_metrics(w_hist, future_returns, rf)
    metrics_fore = portfolio_metrics(w_fore, future_returns, rf)
    metrics_real = portfolio_metrics(w_real, future_returns, rf)

    df_metrics = pd.DataFrame({
        "Historical": metrics_hist,
        "Forecast-based": metrics_fore,
        "Realized optimal": metrics_real
    }, index=["Return", "Volatility", "Sharpe", "Sortino"])

    st.table(df_metrics)

    # 6. Кумулятивная доходность портфелей
    plot_cumulative_returns(future_returns, w_hist, w_fore, w_real, rf)