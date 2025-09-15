import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

st.set_page_config(page_title="Stock Portfolio Analysis", layout="wide")

# Title
st.title("📊 Stock Portfolio Analysis Dashboard")

# File uploader
uploaded_file = st.file_uploader("Upload your portfolio CSV", type=["csv"])

if uploaded_file:
    portfolio = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Portfolio")
    st.dataframe(portfolio)

    tickers = portfolio['Ticker'].tolist()
    allocations = portfolio['Allocation'].values

    # Download price data
    data = yf.download(tickers, period="1y")['Adj Close']
    returns = data.pct_change().dropna()

    # Portfolio returns
    weighted_returns = (returns * allocations).sum(axis=1)
    cumulative_returns = (1 + weighted_returns).cumprod()

    # Daily returns & moving averages
    ma_20 = data.rolling(20).mean()
    ma_50 = data.rolling(50).mean()

    # Sharpe ratio
    sharpe_ratio = np.sqrt(252) * (weighted_returns.mean() / weighted_returns.std())

    # Drawdowns
    cumulative_max = cumulative_returns.cummax()
    drawdowns = (cumulative_returns - cumulative_max) / cumulative_max

    # Layout
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Cumulative Returns")
        st.line_chart(cumulative_returns)

        st.subheader("Sharpe Ratio")
        st.write(f"{sharpe_ratio:.2f}")

    with col2:
        st.subheader("Sector Allocation")
        fig, ax = plt.subplots()
        portfolio.groupby("Sector")["Allocation"].sum().plot.pie(autopct='%1.1f%%', ax=ax)
        ax.set_ylabel("")
        st.pyplot(fig)

        st.subheader("Drawdowns")
        st.area_chart(drawdowns)

    # Moving averages
    st.subheader("Moving Averages")
    st.line_chart(ma_20)
    st.line_chart(ma_50)
else:
    st.info("Upload a CSV file with Ticker, Sector, Allocation columns to start.")
