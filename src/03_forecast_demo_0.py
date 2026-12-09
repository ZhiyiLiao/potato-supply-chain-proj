#!/usr/bin/python
# -*- coding: UTF-8 -*-
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

t001 = pd.read_csv(PROC_DIR / "clean_table001_production_disposition.csv")
wide66 = pd.read_csv(PROC_DIR / "clean_table066_jan1_stocks_wide.csv")
t074 = pd.read_csv(PROC_DIR / "clean_table074_processing_use.csv")

# 1. 口径一致子时期（1998/99 - 2006/07）各月加工节奏
sub_modern = t074[t074["start_year"] >= 1998].copy()
month_cols = ["proc_dec", "proc_jan", "proc_feb", "proc_mar", "proc_apr", "proc_may"]
month_labels = ["Dec", "Jan", "Feb", "Mar", "Apr", "May"]

# 2. 合并供给、库存与加工数据并构建时间序列特征
fall001 = t001[t001["season"] == "Fall"][
    ["year", "production_1k_cwt", "yield_cwt", "shrink_loss_rate", "price_per_cwt"]
].copy()

model_df = (
    t074[["start_year", "crop_year", "proc_entire_season", "processed_through_dec1"]]
    .merge(fall001, left_on="start_year", right_on="year", how="inner")
    .merge(
        wide66[["crop_year", "Reported_Total_1k_cwt", "Idaho", "Washington"]],
        left_on="start_year",
        right_on="crop_year",
        how="inner",
        suffixes=("", "_stock"),
    )
    .sort_values("start_year")
    .reset_index(drop=True)
)

model_df["lag1_proc"] = model_df["proc_entire_season"].shift(1)
model_df["roll3_proc"] = model_df["proc_entire_season"].shift(1).rolling(3).mean()

feat_cols = ["lag1_proc", "roll3_proc", "production_1k_cwt", "Reported_Total_1k_cwt"]
valid_df = model_df.dropna(subset=feat_cols + ["proc_entire_season"]).copy()

# 严格按时间顺序切分，避免未来信息泄露
train = valid_df[valid_df["start_year"] <= 1998]
test = valid_df[valid_df["start_year"] > 1998]

# X_train, y_train = train[feat_cols].values, train["proc_entire_season"].values
# X_test, y_test = test[feat_cols].values
X_train, y_train = train[feat_cols].values, train["proc_entire_season"].values
X_test, y_test = test[feat_cols].values, test["proc_entire_season"].values

X_train_b = np.column_stack([np.ones(len(X_train)), X_train])
X_test_b = np.column_stack([np.ones(len(X_test)), X_test])
beta, _, _, _ = np.linalg.lstsq(X_train_b, y_train, rcond=None)
pred_ols = X_test_b @ beta
pred_naive = test["lag1_proc"].values

mae_naive = np.mean(np.abs(y_test - pred_naive))
mape_naive = np.mean(np.abs((y_test - pred_naive) / y_test)) * 100
mae_ols = np.mean(np.abs(y_test - pred_ols))
mape_ols = np.mean(np.abs((y_test - pred_ols) / y_test)) * 100

print(f"Naive Lag-1  -> MAE: {mae_naive:,.1f} (1k cwt), MAPE: {mape_naive:.2f}%")
print(f"Linear Model -> MAE: {mae_ols:,.1f} (1k cwt), MAPE: {mape_ols:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
m_means = sub_modern[month_cols].mean() / 1000
m_stds = sub_modern[month_cols].std() / 1000
axes[0].bar(month_labels, m_means.values, yerr=m_stds.values, capsize=4, color="#2a9d8f", alpha=0.85)
axes[0].set_title("Monthly Processing (1998/99 - 2006/07, Mean ± SD)")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Processed Volume (Million Cwt)")
for idx_b, val in enumerate(m_means.values):
    axes[0].text(idx_b, val + m_stds.values[idx_b] + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=9)

axes[1].plot(test["crop_year"], y_test / 1000, marker="o", linewidth=2, label="Actual Season Processing")
axes[1].plot(test["crop_year"], pred_naive / 1000, marker="s", linestyle="--", linewidth=1.6, label="Naive Lag-1 Baseline")
axes[1].plot(test["crop_year"], pred_ols / 1000, marker="^", linewidth=2, label="Supply-Stock Linear Model")
axes[1].set_title("Out-of-Sample Backtest (1999/00 - 2006/07)")
axes[1].set_xlabel("Crop Year")
axes[1].set_ylabel("Entire Season Processing (Million Cwt)")
axes[1].tick_params(axis="x", rotation=30)
axes[1].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "regime_and_forecast_demo.png", dpi=150)
plt.close()