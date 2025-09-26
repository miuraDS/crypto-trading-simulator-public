了解しました！
`crypto-trading-simulator` の README に **シミュレーション利回り** や **各時間における資産配分の時系列データ** を Example Outputs に追記した修正版を作成しました。

```markdown
# Crypto Trading Simulator

A Python-based simulator for backtesting trading strategies on cryptocurrency OHLCV data.
This repository demonstrates financial engineering and algorithmic trading skills, focusing on volatility analysis, strategy evaluation, and performance visualization.

---

## 🚀 Features
- Load preprocessed OHLCV data (from [crypto-data-pipeline](https://github.com/your-username/crypto-data-pipeline))
- Simulate trading strategies (long/short, stop-loss, take-profit, etc.)
- Incorporate volatility indicators such as ATR (Average True Range)
- Calculate performance metrics:
  - Cumulative returns
  - Sharpe ratio
  - Maximum drawdown
  - **Annualized yield (利回り)**
- Generate trade logs, equity curves, and **time-series of portfolio allocation**

---

## 📂 Repository Structure
```

crypto-trading-simulator/
├── README.md
├── requirements.txt          # Dependencies
├── data/                     # Input OHLCV data + simulation results
├── notebooks/                # Example notebooks for strategies & results
└── src/
├── strategies/           # Trading strategies (rule-based, indicator-based)
├── simulator/            # Core backtesting engine
├── evaluation/           # Performance metrics & reporting
└── visualization/        # Equity curve, PnL, and trade visualization

````

---

## ⚙️ Installation
```bash
# Clone the repository
git clone https://github.com/your-username/crypto-trading-simulator.git
cd crypto-trading-simulator

# Install dependencies
pip install -r requirements.txt
````

---

## 🛠 Usage

### 1. Run a Simulation

```bash
python src/simulator/run_backtest.py \
    --input ../crypto-data-pipeline/data/btc_ohlc_atr.csv \
    --strategy moving_average \
    --initial_cash 10000 \
    --output data/simulation_results.csv
```

### 2. Evaluate Results

```bash
python src/evaluation/evaluate.py \
    --input data/simulation_results.csv
```

### 3. Visualize Equity Curve

```bash
python src/visualization/plot_equity.py \
    --input data/simulation_results.csv \
    --output data/equity_curve.png
```

---

## 📊 Example Outputs

### Trade Log

| timestamp           | position | price   | size | pnl   |
| ------------------- | -------- | ------- | ---- | ----- |
| 2025-01-01 10:00:00 | LONG     | 42100.0 | 0.5  | 0.0   |
| 2025-01-01 15:00:00 | EXIT     | 42350.0 | 0.5  | 125.0 |

### Performance Metrics

* **Cumulative Return**: +12.5%
* **Annualized Yield (利回り)**: 18.3%
* **Sharpe Ratio**: 1.35
* **Max Drawdown**: -4.8%

### Portfolio Allocation (time-series)

| timestamp           | cash    | btc\_value | portfolio\_total |
| ------------------- | ------- | ---------- | ---------------- |
| 2025-01-01 00:00:00 | 10000.0 | 0.0        | 10000.0          |
| 2025-01-01 10:00:00 | 7900.0  | 2100.0     | 10000.0          |
| 2025-01-01 15:00:00 | 8025.0  | 2200.0     | 10225.0          |

### Equity Curve

![Equity Curve](images/equity_curve.png)

---

## 🔮 Future Work

* Add support for portfolio-level backtesting (multiple symbols)
* Integrate advanced indicators (RSI, MACD, Bollinger Bands, etc.)
* Support reinforcement learning or optimization-based strategy search
* Deploy results dashboard with Streamlit

---

## 📜 License

This project is licensed under the MIT License.
Feel free to use, modify, and share.

---

```

---

この追記により、**「利回り」「時間ごとの資産配分」も出力されること** を明確にアピールできるようになりました。

👉 ご希望に応じて、この README の Example Outputs に「**複数戦略の比較表（例: MAクロス vs ATRブレイクアウトの利回り比較）**」も入れますか？
```
