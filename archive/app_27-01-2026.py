import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import cvxpy as cp
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor
from datetime import datetime, timedelta

# Style Settings
sns.set_style("whitegrid")
st.set_page_config(page_title="Portfolio Optimizer", layout="wide")

# --- FUNCTIONS ---

@st.cache_data
def load_data(tickers, start, end):
    prices = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame()
    prices = prices.dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    return prices, returns

def calculate_sortino(returns, target_return=0):
    downside_returns = returns[returns < target_return]
    if len(downside_returns) < 2:
        return 0
    downside_deviation = np.sqrt(np.mean(downside_returns**2))
    expected_return = returns.mean()
    return expected_return / downside_deviation if downside_deviation != 0 else 0

def estimate_risk_return(returns, horizon_days):
    mu_d = returns.mean()
    cov_d = returns.cov()
    return mu_d * horizon_days, cov_d * horizon_days

def mean_variance_optimization(mu, Sigma, obj_type="max_sharpe"):
    n = len(mu)
    w = cp.Variable(n)
    risk = cp.quad_form(w, Sigma.values)
    
    if obj_type == "min_variance":
        # Pure risk minimization (ignores expected returns)
        objective = cp.Minimize(risk)
        constraints = [cp.sum(w) == 1, w >= 0]
    else:
        # Standard MVO: minimize risk with return constraint
        objective = cp.Minimize(risk)
        constraints = [cp.sum(w) == 1, w @ mu.values >= mu.mean(), w >= 0]
    
    prob = cp.Problem(objective, constraints)
    prob.solve()
    
    if w.value is None:
        return pd.Series(1/n, index=mu.index)
    return pd.Series(w.value, index=mu.index)

def get_arima_forecast_series(series, horizon):
    try:
        model = ARIMA(series, order=(1,0,1))
        fit = model.fit()
        return fit.forecast(steps=horizon)
    except:
        return pd.Series(series.mean(), index=range(horizon))

def get_xgb_forecast_series(series, horizon):
    df = pd.DataFrame({"y": series})
    for l in range(1, 6):
        df[f"lag_{l}"] = df["y"].shift(l)
    df = df.dropna()
    X, y = df.drop("y", axis=1), df["y"]
    model = XGBRegressor(n_estimators=100, max_depth=3)
    model.fit(X, y)
    last = X.iloc[-1].values.reshape(1, -1)
    preds = []
    for _ in range(horizon):
        p = model.predict(last)[0]
        preds.append(p)
        last = np.roll(last, -1)
        last[0, -1] = p
    return pd.Series(preds)

# --- STREAMLIT INTERFACE ---

st.title("📈 Portfolio Forecasting & Optimization")

# SIDEBAR
st.sidebar.header("Parameters")
tickers = st.sidebar.multiselect("Select stocks", ["AAPL", "MSFT", "TSLA", "AMZN", "GOOG", "NVDA", "META"], default=["AAPL", "MSFT", "TSLA", "AMZN", "GOOG"])
start_dt = st.sidebar.date_input("Start date", value=pd.to_datetime("2015-01-01"))
end_dt = st.sidebar.date_input("End date", value=pd.to_datetime(datetime.now()))
freq = st.sidebar.selectbox("Frequency", ["Daily", "Monthly", "Yearly"])
horizon_input = st.sidebar.number_input("Forecast horizon (periods)", min_value=1, max_value=365, value=90)

if freq == "Monthly": horizon_days = horizon_input * 21
elif freq == "Yearly": horizon_days = horizon_input * 252
else: horizon_days = horizon_input

method = st.sidebar.selectbox("Display Main Model", ["Historical", "ARIMA", "Minimum Variance", "XGBoost"])

# Run Analysis Button on Main Panel
if st.button("Run Analysis", type="primary"):
    if not tickers:
        st.error("Please select at least one stock.")
    else:
        prices, returns = load_data(tickers, start_dt, end_dt)
        forecast_index = [pd.to_datetime(end_dt) + timedelta(days=i) for i in range(1, horizon_days + 1)]
        _, cov = estimate_risk_return(returns, horizon_days)
        
        # --- CALCULATION FOR ALL STRATEGIES ---
        # 1. ARIMA
        arima_forecasts = {col: get_arima_forecast_series(returns[col], horizon_days) for col in returns.columns}
        mu_arima = pd.Series({col: f.mean() * horizon_days for col, f in arima_forecasts.items()})
        w_arima = mean_variance_optimization(mu_arima, cov, "max_sharpe")
        
        # 2. XGBoost
        xgb_forecasts = {col: pd.Series(get_xgb_forecast_series(returns[col], horizon_days).values, index=forecast_index) for col in returns.columns}
        mu_xgb = pd.Series({col: f.mean() * horizon_days for col, f in xgb_forecasts.items()})
        w_xgb = mean_variance_optimization(mu_xgb, cov, "max_sharpe")
        
        # 3. Minimum Variance (uses historical mu for metrics only)
        mu_hist, _ = estimate_risk_return(returns, horizon_days)
        w_min_var = mean_variance_optimization(mu_hist, cov, "min_variance")

        # Select model to display in charts
        if method == "ARIMA":
            current_w, current_f, current_mu = w_arima, arima_forecasts, mu_arima
        elif method == "XGBoost":
            current_w, current_f, current_mu = w_xgb, xgb_forecasts, mu_xgb
        elif method == "Minimum Variance":
            current_w, current_f, current_mu = w_min_var, None, mu_hist
        else:
            current_w, current_f, current_mu = w_arima, None, mu_hist

        # --- PRICE & RETURN FORECAST CHARTS ---
        st.subheader(f"Price & Log-Return Forecast (Displaying: {method})")
        cols = st.columns(len(tickers))
        date_fmt = mdates.DateFormatter('%d-%m-%Y')

        for i, ticker in enumerate(tickers):
            with cols[i]:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 8))
                hist_ret = returns[ticker].iloc[-30:]
                hist_pr = prices[ticker].iloc[-30:]

                ax1.plot(hist_ret.index, hist_ret, label="History")
                if current_f:
                    f_plot = current_f[ticker]
                    f_plot.index = forecast_index
                    ax1.plot(f_plot.index, f_plot, color='red', label="Forecast")
                ax1.set_title(f"{ticker} Returns")
                ax1.xaxis.set_major_formatter(date_fmt)
                plt.setp(ax1.get_xticklabels(), rotation=45)

                ax2.plot(hist_pr.index, hist_pr, label="History")
                if current_f:
                    last_price = prices[ticker].iloc[-1]
                    f_prices = last_price * np.exp(np.cumsum(current_f[ticker]))
                    ax2.plot(forecast_index, f_prices, color='green', label="Price Forecast")
                ax2.set_title(f"{ticker} Price")
                ax2.xaxis.set_major_formatter(date_fmt)
                plt.setp(ax2.get_xticklabels(), rotation=45)
                fig.tight_layout()
                st.pyplot(fig)

        # --- COMPARISON TABLE ---
        st.divider()
        st.subheader("Strategy Comparison (Summary)")

        def get_metrics(w, mu_val, cov_val, ret_series):
            r = w @ mu_val
            v = np.sqrt(w @ cov_val @ w)
            s = r / v if v != 0 else 0
            sort = calculate_sortino(ret_series @ w) * np.sqrt(horizon_days)
            return [f"{r:.4f}", f"{v:.4f}", f"{s:.4f}", f"{sort:.4f}"]

        comp_data = {
            "ARIMA": get_metrics(w_arima, mu_arima, cov, returns),
            "XGBoost": get_metrics(w_xgb, mu_xgb, cov, returns),
            "Min Variance": get_metrics(w_min_var, mu_hist, cov, returns)
        }
        st.table(pd.DataFrame(comp_data, index=["Return", "Volatility", "Sharpe Ratio", "Sortino Ratio"]))

        # --- OPTIMAL ALLOCATION (Main Method) ---
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader(f"Allocation: {method}")
            
            # Фильтруем веса более 0.01% для визуальной чистоты
            plot_data = current_w[current_w > 0.0001]
            
            if not plot_data.empty:
                # Увеличиваем размер фигуры, чтобы подписи влезли
                fig_p, ax_p = plt.subplots(figsize=(7, 7))
                                
                wedges, texts, autotexts = ax_p.pie( # Отрисовка Pie Chart
                    plot_data, 
                    labels=plot_data.index, 
                    autopct='%1.2f%%', 
                    startangle=140,
                    colors=sns.color_palette("viridis", len(plot_data)),
                    textprops={'fontweight': 'bold', 'fontsize': 14} 
                )
                for autotext in autotexts:
                    autotext.set_fontsize(14) # Увеличиваем шрифт процентов внутри секторов
                
                st.pyplot(fig_p)
            else:
                st.warning("No significant allocations to display.")

        with c2:
            st.subheader("Efficient Frontier")
            
            target_rets = np.linspace(current_mu.min(), current_mu.max(), 30)
            vols = []
            for tr in target_rets:
                w_opt = cp.Variable(len(current_mu))
                p = cp.Problem(cp.Minimize(cp.quad_form(w_opt, cov.values)), [cp.sum(w_opt) == 1, w_opt @ current_mu.values >= tr, w_opt >= 0])
                p.solve()
                if w_opt.value is not None: vols.append(np.sqrt(w_opt.value @ cov.values @ w_opt.value))
            
            fig_ef, ax_ef = plt.subplots()
            ax_ef.plot(vols, target_rets[:len(vols)], 'g--', label="Frontier")
            p_vol = np.sqrt(current_w @ cov @ current_w)
            p_ret = current_w @ current_mu
            ax_ef.scatter(p_vol, p_ret, color='red', s=100, label="Selected Optimal")
            ax_ef.set_xlabel("Risk")
            ax_ef.set_ylabel("Return")
            ax_ef.legend()
            st.pyplot(fig_ef)