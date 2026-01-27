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
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

# Style Settings
sns.set_style("whitegrid")
st.set_page_config(page_title="Portfolio Optimizer Pro", layout="wide")

# --- FUNCTIONS ---

@st.cache_data
def load_data(tickers, start, end):
    prices = yf.download(tickers, start=start, end=end, auto_adjust=True)["Close"]
    if isinstance(prices, pd.Series): prices = prices.to_frame()
    prices = prices.dropna()
    returns = np.log(prices / prices.shift(1)).dropna()
    return prices, returns

def calculate_max_drawdown(return_series):
    cumulative = np.exp(return_series.cumsum())
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    return drawdown.min()

def calculate_sortino(returns, target_return=0, annualize_factor=252):
    downside_returns = returns[returns < target_return]
    if len(downside_returns) < 2: return 0
    downside_deviation = np.sqrt(np.mean(downside_returns**2))
    sortino = returns.mean() / downside_deviation if downside_deviation != 0 else 0
    return sortino * np.sqrt(annualize_factor)

def mean_variance_optimization(mu, Sigma, obj_type="max_sharpe"):
    n = len(mu)
    w = cp.Variable(n)
    risk = cp.quad_form(w, Sigma.values)
    if obj_type == "min_variance":
        objective = cp.Minimize(risk)
        constraints = [cp.sum(w) == 1, w >= 0]
    else:
        objective = cp.Minimize(risk)
        constraints = [cp.sum(w) == 1, w @ mu.values >= mu.mean(), w >= 0]
    prob = cp.Problem(objective, constraints)
    prob.solve()
    return pd.Series(w.value if w.value is not None else 1/n, index=mu.index)

def get_accuracy_metrics(actual, forecast):
    rmse = np.sqrt(mean_squared_error(actual, forecast))
    mape = mean_absolute_percentage_error(actual, forecast) * 100
    return rmse, mape

# --- INTERFACE ---

st.title("📈 Portfolio Forecasting & Optimization")

# SIDEBAR
st.sidebar.header("Parameters")
tickers = st.sidebar.multiselect("Select Assets", ["AAPL", "MSFT", "TSLA", "AMZN", "GOOG", "NVDA", "META", "NFLX"], default=["AAPL", "MSFT", "TSLA", "AMZN"])
start_dt = st.sidebar.date_input("Start Date", value=pd.to_datetime("2015-01-01"))
end_dt = st.sidebar.date_input("End Date", value=pd.to_datetime(datetime.now()))
freq = st.sidebar.selectbox("Horizon Frequency", ["Daily", "Monthly", "Yearly"])
horizon_input = st.sidebar.number_input("Forecast Horizon (periods)", min_value=1, max_value=365, value=30)

h_days = horizon_input if freq == "Daily" else (horizon_input * 21 if freq == "Monthly" else horizon_input * 252)
run_button = st.sidebar.button("Run Analysis", type="primary")

tab1, tab2, tab3, tab4 = st.tabs(["Historical Data", "Portfolio Optimization", "Forecasting", "Summary"])

if run_button or 'data_loaded' not in st.session_state:
    if not tickers:
        st.error("Please select assets to proceed.")
    else:
        st.session_state.data_loaded = True
        prices, returns = load_data(tickers, start_dt, end_dt)
        forecast_idx = [pd.to_datetime(end_dt) + timedelta(days=i) for i in range(1, h_days + 1)]
        cov_horizon = returns.cov() * h_days
        mu_hist_h = returns.mean() * h_days

        # MODEL CALCULATIONS
        arima_f = {c: ARIMA(returns[c], order=(1,0,1)).fit().forecast(h_days) for c in returns.columns}
        mu_arima = pd.Series({c: f.mean() * h_days for c, f in arima_f.items()})
        w_arima = mean_variance_optimization(mu_arima, cov_horizon)

        xgb_f = {}
        for c in returns.columns:
            df_x = pd.DataFrame({"y": returns[c]})
            for l in range(1, 4): df_x[f"l_{l}"] = df_x["y"].shift(l)
            df_x = df_x.dropna()
            m = XGBRegressor().fit(df_x.drop("y", axis=1), df_x["y"])
            last_feat = df_x.drop("y", axis=1).iloc[-1].values.reshape(1,-1)
            preds = []
            for _ in range(h_days):
                p = m.predict(last_feat)[0]; preds.append(p); last_feat = np.roll(last_feat, -1); last_feat[0, -1] = p
            xgb_f[c] = pd.Series(preds, index=forecast_idx)
        mu_xgb = pd.Series({c: f.mean() * h_days for c, f in xgb_f.items()})
        w_xgb = mean_variance_optimization(mu_xgb, cov_horizon)
        w_min_var = mean_variance_optimization(mu_hist_h, cov_horizon, "min_variance")

        # --- TAB 1: HISTORICAL DATA ---
        with tab1:
            st.header("Historical Performance Analysis")
            yg = prices.resample('Y').last().pct_change().dropna()
            yg.index = yg.index.year
            st.subheader("Yearly Growth Breakdown (Relative Color Heatmap)")
            def color_returns(val):
                if val > 0: return f'background-color: rgba(0, 128, 0, {min(val*1.5, 0.8)})'
                elif val < 0: return f'background-color: rgba(139, 0, 0, {min(abs(val)*1.5, 0.8)})'
                return ''
            st.dataframe(yg.style.applymap(color_returns).format("{:.2%}"), use_container_width=True)

            st.subheader(f"Total Period Growth ({start_dt.year} - {end_dt.year})")
            tg = (prices.iloc[-1] / prices.iloc[0] - 1).to_frame("Total Return").sort_values(by="Total Return", ascending=False)
            st.dataframe(tg.style.format("{:.2%}"), use_container_width=True)

            st.subheader("Asset Risk/Return Metrics")
            hist_metrics = pd.DataFrame({
                "Mean Return": returns.mean(), "Volatility": returns.std(),
                "Sharpe (Ann.)": (returns.mean() / returns.std()) * np.sqrt(252),
                "Sortino Ratio": [calculate_sortino(returns[c]) for c in returns.columns],
                "Max Drawdown": [calculate_max_drawdown(returns[c]) for c in returns.columns]
            }, index=tickers)
            def highlight_best_hist(s):
                is_best = s == s.max() if s.name != "Volatility" else s == s.min()
                return ['background-color: #c8e6c9' if v else '' for v in is_best]
            st.table(hist_metrics.style.apply(highlight_best_hist, axis=0).format("{:.4f}"))

            c_h1, c_h2 = st.columns(2)
            with c_h1:
                st.subheader("Correlation Matrix")
                fig_corr, ax_corr = plt.subplots(); sns.heatmap(returns.corr(), annot=True, cmap='RdYlGn', ax=ax_corr)
                st.pyplot(fig_corr)
            with c_h2:
                st.subheader("Price History (Log Scale)")
                fig_p, ax_p = plt.subplots(figsize=(10, 8)); prices.plot(ax=ax_p); st.pyplot(fig_p)

        # --- TAB 2: PORTFOLIO OPTIMIZATION ---
        with tab2:
            st.header("Portfolio Optimization Strategies")
            def get_m(w, mu_v, cov_v, rets):
                r, v = w @ mu_v, np.sqrt(w @ cov_v @ w)
                mdd = calculate_max_drawdown(rets @ w)
                return [r, v, r/v if v!=0 else 0, calculate_sortino(rets @ w, annualize_factor=h_days), mdd]
            comp_df = pd.DataFrame({
                "ARIMA": get_m(w_arima, mu_arima, cov_horizon, returns),
                "Min Variance": get_m(w_min_var, mu_hist_h, cov_horizon, returns),
                "XGBoost": get_m(w_xgb, mu_xgb, cov_horizon, returns)
            }, index=["Return", "Volatility", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown"])
            def highlight_opt(s):
                return ['background-color: #c8e6c9' if (v == s.max() if s.name != "Volatility" else v == s.min()) else '' for v in s]
            st.table(comp_df.style.apply(highlight_opt, axis=1).format("{:.4f}"))
            
            for m_name, m_w, m_mu in [("ARIMA", w_arima, mu_arima), ("Min Variance", w_min_var, mu_hist_h), ("XGBoost", w_xgb, mu_xgb)]:
                st.divider(); st.subheader(f"Strategy Weight Distribution: {m_name}")
                c1, c2 = st.columns(2)
                with c1:
                    fig, ax = plt.subplots(); d = m_w[m_w > 0.001]
                    ax.pie(d, labels=d.index, autopct='%1.2f%%', startangle=140, textprops={'fontsize': 14, 'weight': 'bold'}, colors=sns.color_palette("viridis", len(d)))
                    st.pyplot(fig)
                with c2:
                    st.write("**Efficient Frontier Projection**")
                    t_rets = np.linspace(m_mu.min(), m_mu.max(), 20); v_list = []
                    for tr in t_rets:
                        we = cp.Variable(len(m_mu))
                        prob = cp.Problem(cp.Minimize(cp.quad_form(we, cov_horizon.values)), [cp.sum(we)==1, we @ m_mu.values >= tr, we>=0])
                        prob.solve()
                        if we.value is not None: v_list.append(np.sqrt(we.value @ cov_horizon.values @ we.value))
                    fig_ef, ax_ef = plt.subplots(); ax_ef.plot(v_list, t_rets[:len(v_list)], 'g--')
                    ax_ef.scatter(np.sqrt(m_w @ cov_horizon @ m_w), m_w @ m_mu, color='red', s=100); st.pyplot(fig_ef)

        # --- TAB 3: FORECASTING ---
        with tab3:
            st.header("Forecasting Models Performance")
            mape_acc, rmse_acc = [], []
            for c in tickers:
                train, test = returns[c].iloc[:-h_days], returns[c].iloc[-h_days:]
                if len(test) > 0:
                    fa = ARIMA(train, order=(1,0,1)).fit().forecast(len(test))
                    df_x = pd.DataFrame({"y": train})
                    for l in range(1, 4): df_x[f"l_{l}"] = df_x["y"].shift(l)
                    df_x = df_x.dropna()
                    mx = XGBRegressor().fit(df_x.drop("y", axis=1), df_x["y"])
                    lx = df_x.drop("y", axis=1).iloc[-1].values.reshape(1,-1)
                    px = []
                    for _ in range(len(test)):
                        p = mx.predict(lx)[0]; px.append(p); lx = np.roll(lx, -1); lx[0,-1] = p
                    m_a, r_a = get_accuracy_metrics(test, fa)
                    m_x, r_x = get_accuracy_metrics(test, px)
                    m_m, r_m = get_accuracy_metrics(test, np.full(len(test), train.mean()))
                    mape_acc.append({"Stock": c, "ARIMA": m_a, "MinVar": m_m, "XGBoost": m_x})
                    rmse_acc.append({"Stock": c, "ARIMA": r_a, "MinVar": r_m, "XGBoost": r_x})
            def highlight_min(s): return ['background-color: #c8e6c9' if v == s.min() else '' for v in s]
            st.subheader("Model Prediction Accuracy (MAPE %)")
            st.dataframe(pd.DataFrame(mape_acc).set_index("Stock").style.apply(highlight_min, axis=1).format("{:.4f}"), use_container_width=True)
            st.subheader("Model Prediction Accuracy (RMSE)")
            st.dataframe(pd.DataFrame(rmse_acc).set_index("Stock").style.apply(highlight_min, axis=1).format("{:.4f}"), use_container_width=True)
            
            model_list = [("ARIMA", arima_f), ("Min Variance", {c: np.full(h_days, returns[c].mean()) for c in tickers}), ("XGBoost", xgb_f)]
            for label, f_dict in model_list:
                st.divider(); st.subheader(f"Future Price Projections: {label}")
                for i in range(0, len(tickers), 3):
                    cols = st.columns(3)
                    for j, ticker in enumerate(tickers[i:i+3]):
                        with cols[j]:
                            fig, ax = plt.subplots(figsize=(6,4)); h_p = prices[ticker].iloc[-h_days:]
                            ax.plot(h_p.index, h_p, label="History")
                            f_pr = h_p.iloc[-1] * np.exp(np.cumsum(f_dict[ticker]))
                            ax.plot(forecast_idx, f_pr, 'r--', label="Forecast"); ax.set_title(ticker); ax.legend(); st.pyplot(fig)

        # --- TAB 4: SUMMARY ---
        with tab4:
            st.header("Forecast for the Optimal Portfolio")
            
            # Value Calculation ($1000)
            def get_path(w, f_dict, initial=1000):
                daily = pd.DataFrame(f_dict) @ w
                return initial * np.exp(np.cumsum(daily))

            path_arima = get_path(w_arima, arima_f)
            path_xgb = get_path(w_xgb, xgb_f)
            path_minvar = get_path(w_min_var, {c: np.full(h_days, returns[c].mean()) for c in tickers})

            fig_v, ax_v = plt.subplots(figsize=(12, 6))
            ax_v.plot(forecast_idx, path_arima, label=f"ARIMA Strategy (${path_arima.iloc[-1]:.2f})", color='#1f77b4', lw=2)
            ax_v.plot(forecast_idx, path_minvar, label=f"Min Variance Strategy (${path_minvar.iloc[-1]:.2f})", color='#2ca02c', lw=2)
            ax_v.plot(forecast_idx, path_xgb, label=f"XGBoost Strategy (${path_xgb.iloc[-1]:.2f})", color='#ff7f0e', lw=2)
            ax_v.axhline(1000, color='grey', ls='--', alpha=0.5, label="Initial Investment")
            ax_v.set_title("Projected Value of $1,000 Portfolio Investment")
            ax_v.set_ylabel("Account Balance ($)")
            ax_v.legend(); st.pyplot(fig_v)

            # FINAL RECOMMENDATION
            st.divider()
            st.header("🏁 Investment Recommendation Summary")
            
            # Scoring logic (Sharpe + Return - Volatility)
            scores = comp_df.loc["Sharpe Ratio"] + comp_df.loc["Return"] - comp_df.loc["Volatility"]
            best_m = scores.idxmax()
            
            explanations = {
                "ARIMA": "mathematical stability and historical trend continuation. This is the optimal choice for investors who expect current market cycles to persist.",
                "Min Variance": "risk minimization. This strategy demonstrated the lowest volatility, making it ideal for conservative capital preservation.",
                "XGBoost": "complex non-linear relationships. The machine learning model has adapted to recent price shifts and offers a more 'aggressive' alpha-seeking market view."
            }
            
            st.success(f"### Recommended Strategy: **{best_m}**")
            st.write(f"Based on historical data analysis and backtested accuracy, the **{best_m}** model provides the best risk-adjusted profile for the selected assets.")
            st.write(f"This strategy prioritizes {explanations[best_m]}")
            
            col_a, col_b, col_c = st.columns(3)
            final_val = path_arima.iloc[-1] if best_m=='ARIMA' else (path_xgb.iloc[-1] if best_m=='XGBoost' else path_minvar.iloc[-1])
            col_a.metric("Projected Value", f"${final_val:.2f}")
            col_b.metric("Sortino Ratio", f"{comp_df.loc['Sortino Ratio', best_m]:.4f}")
            col_c.metric("Max Drawdown", f"{comp_df.loc['Max Drawdown', best_m]:.2%}")