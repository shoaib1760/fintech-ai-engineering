Inspect my existing Month 1 lab notebooks in this workspace first to see how we load the 1-minute SPY 500 data and compute our 4 stationary, zero-leakage features (`FracDiff_04`, `Causal_Vol_30m`, `Causal_EMA_30m`, `Causal_ZScore_30m`). Do NOT modify or overwrite any Month 1 files.

Now, create a new directory `month-02-sequence-dl/` and build two simple, CPU-only Jupyter Notebooks for our Month 2 Class 1 Lab (2-hour undergraduate sprint):
1. `l05_l07_quantile_lstm_starter.ipynb` (70% pre-written scaffolding with 4 clear `# TODO` blocks for students)
2. `l05_l07_quantile_lstm_solution.ipynb` (fully completed, verified instructor reference)

### Simplicity & CPU-First Requirements
- **Strict CPU-Only (No GPU / No CUDA):** Force `device = torch.device("cpu")` everywhere so students never hit CUDA mismatch errors or Colab GPU limits, and can run it on any normal laptop.
- **Fast Training (<30 seconds on CPU):** Keep the PyTorch `QuantileLSTM` ultra-lightweight (`1 LSTM layer`, `hidden_size=32`, `batch_size=64`, `15 epochs`). If the SPY dataset has more than ~5,000 rows, slice the most recent 3,000–5,000 bars so training stays fast and responsive on student CPUs.
- **Roll-Number Personalization:** At the top of the notebook, set `STUDENT_ID = 0  # Replace with last 2 digits of Roll #`. Use it to set the random seed and vary `LOOKBACK = 30 + (STUDENT_ID % 3) * 15` (30, 45, or 60 bars).
- **Reuse Month 1 Data Pipeline:** Load the exact same SPY 500 dataset and compute the exact same 4 stationary features (`FracDiff_04`, `Causal_Vol_30m`, `Causal_EMA_30m`, `Causal_ZScore_30m`). Print the 2D shape `(Rows, 4)` first.
- **Target (`y`):** Next-bar SPY log return.

### Structure the Starter Notebook into 4 Progressive `# TODO` Tasks
1. **Task 1 — Causal Scaling & 3D Sliding Windows:**
   - Convert the 2D `(Rows, 4)` feature table into 3D tensors `(Samples, LOOKBACK, 4)`.
   - Fit `StandardScaler` STRICTLY on training indices (never on test data).
   - Include a pre-written **Zero-Leakage Unit Test cell** that prints `PASSED` when implemented correctly.
2. **Task 2 — Purged & Embargoed Split (CPCV-Lite):**
   - Implement a simple 3-fold `PurgedEmbargoTimeSeriesSplit` where Fold 2 places the Test block in the middle (`[TRAIN] [PURGE] [TEST] [EMBARGO] [TRAIN]`), with `purge_size = LOOKBACK` and an `embargo_size` cooldown buffer.
   - Plot the Train / Purge / Test / Embargo timeline using matplotlib.
3. **Task 3 — Lightweight Quantile LSTM & Pinball Loss:**
   - Students complete the **Quantile Pinball Loss** function for `q = [0.10, 0.50, 0.90]`.
   - Train the 1-layer CPU LSTM and run a quick **Leaky Random Split vs. Purged Split** comparison so students see how random shuffling creates fake, overly optimistic loss.
4. **Task 4 — Risk Band Plot, Artifact Export & Analyst Takeaway:**
   - Plot actual unseen SPY returns against the predicted **10th (Crash Floor)**, **50th (Median)**, and **90th (Upside Ceiling)** bands.
   - Print **Tail Coverage %** (percentage of actual returns falling below the 10th-percentile line; target ~10%).
   - Save `lstm_quantile.pt`, `lstm_scaler.pkl`, and `test_predictions.csv` (timestamp, actual_return, q10, q50, q90) for next week's Class 2 backtester.
   - End with a short 5-line Markdown "Risk Analyst" reflection prompt.

Run `l05_l07_quantile_lstm_solution.ipynb` end-to-end on CPU to verify it finishes in under 1 minute with no errors, NaN losses, or unit-test failures.