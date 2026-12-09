# Market Regime Dashboard

Daily decision tool from the capstone project **"Detecting Market Regimes for Adaptive Portfolio Allocation: A Machine Learning and Optimization Framework for Multi-Asset Investment Decisions"** (Shreem Patel, 2026).

Open the app, click **Check today's market**, and it will:
1. Download the latest daily prices for SPY, TLT, GLD, SHY and the VIX from Yahoo Finance.
2. Detect today's market regime (Calm, Normal or Crisis) with the project's final strategy: a Hidden Markov Model learned on 2005-2018, a 5-day confirmation rule and a 21-day rebound rule.
3. Show whether to trade today and the recommended portfolio for each investor type.

Files: `app.py` (the app) and `requirements.txt` (libraries).

Educational tool, not financial advice.
