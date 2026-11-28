# 🧠 Month 2: Sequence Deep Learning & Probabilistic Forecasting
### *Lab 05-07: Quantile LSTM & Purged Cross-Validation*

Welcome to **Month 2** of the FinTech AI Engineering course! This module transitions from Tabular Machine Learning to **Sequential Deep Learning** applied to continuous financial time series.

---

## 🎯 Core Concepts Covered

1. **Failure of Point Forecasts**:
   - Why predicting $\mathbb{E}[y|X]$ (conditional mean) is inadequate for risk management.
   - Point forecasts fail to capture asymmetric tail risks, volatility clustering, and liquidation boundaries.
2. **Quantile Regression & Pinball Loss**:
   - Estimating three probabilistic corridors simultaneously:
     - $\hat{q}_{10}$ (**10th Percentile / Crash Floor**): Value-at-Risk boundary where only 10% of drawdowns should penetrate.
     - $\hat{q}_{50}$ (**50th Percentile / Median**): Robust directional trajectory.
     - $\hat{q}_{90}$ (**90th Percentile / Upside Ceiling**): Breakout boundary.
   - Asymmetric linear pinball loss:
     $$\mathcal{L}_\tau(y, \hat{y}) = \max\Big(\tau(y - \hat{y}), (\tau - 1)(y - \hat{y})\Big)$$
3. **Causal Scaling & 3D Sliding Windows**:
   - Transforming tabular $(N, 4)$ data into sequential $(N, \text{LOOKBACK}, 4)$ tensors.
   - Fitting `StandardScaler` strictly on training folds to prevent future mean/variance leakage.
4. **Purged & Embargoed Cross-Validation (CPCV-Lite)**:
   - Why standard K-Fold CV creates massive leakage with overlapping sequence windows.
   - Enforcing a **Purge Window** ($\text{size} = \text{LOOKBACK}$) before the test set and an **Embargo Buffer** after the test set.
5. **Production Artifacts Export**:
   - Saving `lstm_quantile.pt` (model weights), `lstm_scaler.pkl` (preprocessor), and `test_predictions.csv` for downstream portfolio backtesting.

---

## 📂 Notebooks in this Directory

| Notebook | Target Audience | Description |
| :--- | :--- | :--- |
| [`l05_l07_quantile_lstm_starter.ipynb`](./l05_l07_quantile_lstm_starter.ipynb) | **Students (2-Hour Lab Sprint)** | 70% pre-written scaffolding with 4 clear `# TODO` blocks for student implementation. |
| [`l05_l07_quantile_lstm_solution.ipynb`](./l05_l07_quantile_lstm_solution.ipynb) | **Instructors & Reference** | 100% completed, verified reference implementation. |

---

## ⚡ Execution Requirements

- **Strict CPU-Only**: Explicitly configured for `device = torch.device("cpu")`. Runs smoothly on any student laptop with zero CUDA dependencies.
- **Fast Training**: Lightweight 1-layer LSTM (`hidden_size=32`, `15 epochs`) training in $< 15$ seconds on CPU.
- **Roll-Number Personalization**: `LOOKBACK = 30 + (STUDENT_ID % 3) * 15` ensures unique experimental parameters per student.
