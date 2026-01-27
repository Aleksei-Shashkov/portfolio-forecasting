# Portfolio Forecasting and Optimization: An Introduction to Financial Engineering  

## Project Overview
![Portfolio Forecasting & Optimization](docs/Portfolio_forecasting.png)
This mini-project is designed to convert simple English questions into SQL queries and retrieve the results from a database (by using the Chinook music store database: https://github.com/lerocha/chinook-database).

## Data  

I used the **Yahoo Finance API** through the `yfinance` Python package.  

- **Assets**: US equities (e.g., AAPL, MSFT, TSLA, AMZN, GOOG).  
- **Price type**: Adjusted closing prices (to account for dividends and stock splits).  
- **Frequency**: User-defined (daily, monthly, yearly).  
- **Date range**: User-defined — ensure you handle enough historical data to compute returns and allow for a forecasting window.  

## Mission Objectives  
This project simulates a **real technical interview case study** where you apply **financial engineering**, **machine learning**, and **data science** skills to create an interactive application for portfolio analysis.  

- Understand **time-series manipulations** (returns, volatility, correlations).  
- Apply **time-series forecasting** methods to predict future prices.  
- Gain familiarity with **finance vocabulary** (Sharpe ratio, Sortino ratio, efficient frontier).  
- Tackle an **optimization problem** using mean-variance portfolio theory.  
- Deploy an interactive **Streamlit app** for user exploration.  


## The task  
- Input: user selects **stocks, date range, frequency**.  
- Output:  
  - The **optimal portfolio weights** via mean-variance optimization.  
  - Visualization of the **efficient frontier**.  
  - Key portfolio metrics: **return, volatility, Sharpe ratio, Sortino ratio**.  

1. Forecast **future stock prices** over a new time range.  
2. Construct the **optimal portfolio** using forecasted data.  
3. Compute the **true realized optimal portfolio** from actual future prices.  
4. Compare all three portfolios:  
   - Historical-based optimization.  
   - Forecast-based optimization.  
   - Actual realized optimal.  

## Roadmap  

1. **Finance vocabulary**: review portfolio theory, returns, volatility, covariance, Sharpe and Sortino ratios.  
2. **Explore Portfolio Visualizer** for user experience inspiration.  
3. **Implement optimization**.  
4. **Choose forecasting framework**
5. **Develop the web app** in **Streamlit**:  
   - User inputs: stock list, time range, frequency.  
   - Outputs: optimal portfolio allocation, efficient frontier chart, performance metrics.  
   - Optional tabs: historical vs forecast vs realized portfolios.

## Tools & Libraries  

- **Data acquisition**: `yfinance` (Yahoo Finance API).  
- **Data manipulation**: `pandas`, `numpy`.  
- **Portfolio optimization**: `Riskfolio-Lib` or `PyPortfolioOpt`.  
- **Forecasting**: `ARIMA`, `Min Variance`, `XGBoost`.  
- **Visualization**: `matplotlib`, `plotly`.  
- **Deployment**: `Streamlit`.  

## Application description
This Streamlit application provides an end-to-end, interactive environment for portfolio analysis, optimization, and forecasting, designed to guide users from historical insights to actionable investment decisions.

The application is structured around four main tabs, each answering a key investment question:

### 📊 1. Historical Data — “What happened in the past?”
This section helps users understand historical performance and risk characteristics of selected assets:
Yearly Growth Heatmap: Visualizes annual returns with color intensity (green for strong growth, red for crashes).
Total Period Growth: Ranks assets by cumulative return over the selected period.
Risk/Return Metrics Table: Displays and highlights best-performing assets across key metrics.
Correlation Matrix: Shows how assets move relative to each other, helping assess diversification benefits.

### ⚖️ 2. Portfolio Optimization — “How should I distribute my money today?”
This tab focuses on constructing optimal portfolios using different strategies:
- ARIMA-based optimization (momentum-oriented).
- Minimum Variance portfolio (risk-minimization focused).
- XGBoost-based optimization (machine learning-driven pattern detection).
Efficient Frontier visualization illustrating the optimal risk–return trade-off, with the selected portfolio highlighted.

### 🔮 3. Forecasting — “What is likely to happen next?”
This section evaluates and visualizes future expectations:
- Model accuracy metrics using backtesting:
-- MAPE (Mean Absolute Percentage Error)
-- RMSE (Root Mean Square Error)
- Price projections for each asset, showing historical prices alongside forecasted trends.

### 🧠 4. Summary — “What is the final verdict?”
The final tab synthesizes all results into clear conclusions:
- Projected portfolio value based on a simulated $1,000 investment.
- AI-driven investment recommendation, selecting the most balanced portfolio using a weighted score combining return and risk.

Overall, the application combines financial engineering principles, statistical modeling, and machine learning to deliver an intuitive yet technically rigorous portfolio decision-support tool.

## Deliverables  

- A **Streamlit web app** where users can test portfolio optimization interactively.  
- **Visualizations**: efficient frontier, portfolio allocations, risk-return trade-offs.  
- **Metrics**: historical vs forecasted vs realized performance (returns, volatility, Sharpe, Sortino).

## **Timeline**
This solo project was completed over 5 days.

## 📌 Personal context note
This project was done as part of the AI & Data Science Bootcamp at BeCode (Ghent), class of 2025-2026. 
Feel free to reach out or connect with me on [LinkedIn](https://www.linkedin.com/in/shashkov-aleksei/)!