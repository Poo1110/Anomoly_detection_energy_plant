# Anomaly Detection — Energy Manufacturing Plant

Binary anomaly detection on **1.6M+ sensor readings** from an energy manufacturing plant. The project benchmarks **nine models**, handles heavy class imbalance, validates on a **time-ordered split** (no future leakage), and explains predictions with **SHAP**.

## Problem
Each row is a reading from 5 sensors (`X1`–`X5`) at a point in time. The label is `0` (normal) or `1` (anomaly). Anomalies are rare, so plain accuracy is misleading: a model that always predicts "normal" would score very high accuracy and catch nothing.

## Approach
1. **Exploration:** missing values, class imbalance, IQR outliers, correlations, anomaly rate over time.
2. **Time-aware split:** earliest 80% of `train.csv` is used for fitting, latest 20% for validation (early stopping, choosing `k`, choosing the threshold). Final scores come from `test.csv`.
3. **Feature engineering (5 raw sensors → 44 model features):** calendar features, row-wise statistics (mean, std, range, skew, kurtosis, coefficient of variation), sensor ratios/differences/products, IQR outlier flags, z-scores and log transforms. All data-dependent statistics are learned on the fit block only.
4. **Imbalance handling:** class weights / `scale_pos_weight`, plus an **F1-optimal decision threshold** chosen on validation data instead of the default 0.5.
5. **Models:** Logistic Regression, SVM (RBF), KNN, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost, Neural Network (Keras).
6. **Tuning:** `RandomizedSearchCV` on XGBoost with `TimeSeriesSplit`, scored on PR-AUC.
7. **Robustness:** 4-fold walk-forward backtest over the whole training period.
8. **Explainability:** SHAP summary and per-prediction waterfall plots.
9. **Error analysis:** false alarms vs missed anomalies.

## Metrics
F1 on the anomaly class, precision, recall, PR-AUC and ROC-AUC. PR-AUC and F1 are used for ranking because ROC-AUC looks flattering when normal rows dominate.

## Results
> Add your own results here after running the notebook. Paste the table from section 14 (`model_comparison.csv`) and the walk-forward summary from section 12.

## Limitations and next steps
- The threshold maximises F1; a real deployment should use the actual cost of a missed anomaly versus a false alarm.
- Add probability calibration and drift monitoring (for example PSI) before production use.
- Try unsupervised baselines (Isolation Forest, autoencoder) for settings where labels are scarce.

## How to run
```bash
git clone https://github.com/Poo1110/anomaly-detection-energy-plant.git
cd anomaly-detection-energy-plant
pip install -r requirements.txt
# put train.csv and test.csv in the data/ folder (not included, see below)
jupyter notebook anomaly_detection_energy_plant.ipynb
```
The full run (nine models plus tuning) takes a while on 1.6M rows. Lower `N_ITER` in section 11 or sample the data to speed it up.

## Data
The dataset is not included because of its size and licence. Expected files: `data/train.csv` and `data/test.csv` with columns `ID`, `Date`, `X1`–`X5` and `target` (the test file may omit `target`; then scores are reported on the validation block).

## Tech stack
Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, CatBoost, TensorFlow/Keras, SHAP, Matplotlib, Seaborn.

## Author
**Pooja Ambupe** — [LinkedIn](https://linkedin.com/in/poojaambupe) · [GitHub](https://github.com/Poo1110)
