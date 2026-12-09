from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

# 1. 口径一致子时期（1998/99 - 2006/07）各月加工节奏（单位：吨）
sub_modern = t074[t074["start_year"] >= 1998].copy()
month_cols = [
    "proc_dec_ton",
    "proc_jan_ton",
    "proc_feb_ton",
    "proc_mar_ton",
    "proc_apr_ton",
    "proc_may_ton",
]
month_labels = ["Dec", "Jan", "Feb", "Mar", "Apr", "May"]

print("=== Modern Regime (1998/99 - 2006/07) Monthly Processing (10,000 Tons) ===")
print((sub_modern[month_cols] / 10000.0).describe().round(2))

# 2. 合并秋薯供给、1月1日库存与全季加工量（单位：吨）
fall001 = t001[t001["season"] == "Fall"][
    ["year", "production_ton", "yield_ton_per_mu", "shrink_loss_rate", "price_cny_per_ton"]
].copy()

model_df = (
    t074[["start_year", "crop_year", "proc_entire_season_ton", "processed_through_dec1_ton"]]
    .merge(fall001, left_on="start_year", right_on="year", how="inner")
    .merge(
        wide66[["crop_year", "reported_total_ton", "Idaho_ton", "Washington_ton"]],
        left_on="start_year",
        right_on="crop_year",
        how="inner",
        suffixes=("", "_stock"),
    )
    .sort_values("start_year")
    .reset_index(drop=True)
)

model_df["lag1_proc_ton"] = model_df["proc_entire_season_ton"].shift(1)
model_df["roll3_proc_ton"] = model_df["proc_entire_season_ton"].shift(1).rolling(3).mean()

feat_cols = ["lag1_proc_ton", "roll3_proc_ton", "production_ton", "reported_total_ton"]
valid_df = model_df.dropna(subset=feat_cols + ["proc_entire_season_ton"]).copy()

# 严格按时间顺序切分训练集与测试集
train = valid_df[valid_df["start_year"] <= 1998]
test = valid_df[valid_df["start_year"] > 1998]

X_train, y_train = train[feat_cols].values, train["proc_entire_season_ton"].values
X_test, y_test = test[feat_cols].values, test["proc_entire_season_ton"].values

X_train_b = np.column_stack([np.ones(len(X_train)), X_train])
X_test_b = np.column_stack([np.ones(len(X_test)), X_test])
beta, _, _, _ = np.linalg.lstsq(X_train_b, y_train, rcond=None)
pred_ols = X_test_b @ beta
pred_naive = test["lag1_proc_ton"].values

mae_naive = np.mean(np.abs(y_test - pred_naive))
mape_naive = np.mean(np.abs((y_test - pred_naive) / y_test)) * 100.0
mae_ols = np.mean(np.abs(y_test - pred_ols))
mape_ols = np.mean(np.abs((y_test - pred_ols) / y_test)) * 100.0

print(f"\n=== Backtest (1999-2006, n={len(test)}) in Metric Tons ===")
print(f"Naive Lag-1  -> MAE: {mae_naive:,.1f} tons, MAPE: {mape_naive:.2f}%")
print(f"Linear Model -> MAE: {mae_ols:,.1f} tons, MAPE: {mape_ols:.2f}%")
for yr, yt, pn, po in zip(test["crop_year"], y_test, pred_naive, pred_ols):
    print(f"  {yr}: Actual={yt:,.0f} t | Lag1={pn:,.0f} t | Pred={po:,.0f} t")

# 3. 绘图（以“万吨”展示更直观）
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

m_means = sub_modern[month_cols].mean() / 10000.0
m_stds = sub_modern[month_cols].std() / 10000.0
axes[0].bar(month_labels, m_means.values, yerr=m_stds.values, capsize=4, color="#2a9d8f", alpha=0.85)
axes[0].set_title("Monthly Processing (1998/99 - 2006/07, 10,000 Tons)")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Processed Volume (10,000 Tons)")
for idx_b, val in enumerate(m_means.values):
    axes[0].text(idx_b, val + m_stds.values[idx_b] + 0.08, f"{val:.1f}", ha="center", va="bottom", fontsize=9)

axes[1].plot(test["crop_year"], y_test / 10000.0, marker="o", linewidth=2, label="Actual Season Processing")
axes[1].plot(test["crop_year"], pred_naive / 10000.0, marker="s", linestyle="--", linewidth=1.6, label="Naive Lag-1 Baseline")
axes[1].plot(test["crop_year"], pred_ols / 10000.0, marker="^", linewidth=2, label="Supply-Stock Linear Model")
axes[1].set_title("Out-of-Sample Backtest (1999/00 - 2006/07, 10,000 Tons)")
axes[1].set_xlabel("Crop Year")
axes[1].set_ylabel("Entire Season Processing (10,000 Tons)")
axes[1].tick_params(axis="x", rotation=30)
axes[1].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "regime_and_forecast_demo_ton.png", dpi=150)
plt.close()
print("\n图表已保存至 outputs/figures/regime_and_forecast_demo_ton.png")