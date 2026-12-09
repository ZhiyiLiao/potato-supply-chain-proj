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
long66 = pd.read_csv(PROC_DIR / "clean_table066_jan1_stocks_long.csv")
t074 = pd.read_csv(PROC_DIR / "clean_table074_processing_use.csv")

# 1. 核查 Table066 各州非空年份与汇总差异
state_cols = [c for c in wide66.columns if c not in {"crop_year", "Reported_Total_1k_cwt"}]
state_sum = wide66[state_cols].sum(axis=1, skipna=True)
wide66["sum_of_listed_states"] = state_sum
wide66["diff_total_vs_sum"] = wide66["Reported_Total_1k_cwt"] - wide66["sum_of_listed_states"]

print("=== Table066 汇总差异非零的年份（前15条） ===")
diff_rows = wide66[wide66["diff_total_vs_sum"].abs() > 1e-6][
    ["crop_year", "Reported_Total_1k_cwt", "sum_of_listed_states", "diff_total_vs_sum"]
]
print(diff_rows.head(15).to_string(index=False))

# 2. 构建“1月1日库存 vs 12月1日后加工量”的库存覆盖比指标
df_stock_proc = wide66[["crop_year", "Reported_Total_1k_cwt", "Idaho", "Washington"]].merge(
    t074[["start_year", "crop_year", "post_dec1_total", "proc_entire_season"]],
    left_on="crop_year",
    right_on="start_year",
    how="inner",
    suffixes=("_stock", "_proc"),
)
df_stock_proc["stock_to_post_dec1_proc"] = (
    df_stock_proc["Reported_Total_1k_cwt"] / df_stock_proc["post_dec1_total"]
)

print("\n=== 库存/12月1日后加工量 比值最低的 5 个年份（相对偏紧） ===")
print(
    df_stock_proc.nsmallest(5, "stock_to_post_dec1_proc")[
        ["crop_year_stock", "Reported_Total_1k_cwt", "post_dec1_total", "stock_to_post_dec1_proc"]
    ].round(3).to_string(index=False)
)

print("\n=== 库存/12月1日后加工量 比值最高的 5 个年份（相对宽松） ===")
print(
    df_stock_proc.nlargest(5, "stock_to_post_dec1_proc")[
        ["crop_year_stock", "Reported_Total_1k_cwt", "post_dec1_total", "stock_to_post_dec1_proc"]
    ].round(3).to_string(index=False)
)

# 3. 绘制加工节奏季节性分布箱线图（Dec - May）
month_cols = ["proc_dec", "proc_jan", "proc_feb", "proc_mar", "proc_apr", "proc_may"]
month_long = t074.melt(
    id_vars=["crop_year"],
    value_vars=month_cols,
    var_name="month",
    value_name="proc_1k_cwt",
)
month_order = ["proc_dec", "proc_jan", "proc_feb", "proc_mar", "proc_apr", "proc_may"]
month_labels = ["Dec", "Jan", "Feb", "Mar", "Apr", "May"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

sns.boxplot(data=month_long, x="month", y="proc_1k_cwt", order=month_order, ax=axes[0])
axes[0].set_xticklabels(month_labels)
axes[0].set_title("Monthly Processing Distribution (1,000 cwt)")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Processed Volume (1,000 cwt)")

axes[1].plot(
    df_stock_proc["crop_year_stock"],
    df_stock_proc["stock_to_post_dec1_proc"],
    marker="o",
    markersize=4,
    linewidth=1.6,
)
axes[1].axhline(
    df_stock_proc["stock_to_post_dec1_proc"].mean(),
    color="tab:red",
    linestyle="--",
    label=f"Mean ({df_stock_proc['stock_to_post_dec1_proc'].mean():.2f})",
)
axes[1].set_title("Jan 1 Stocks / Post-Dec1 Processing Ratio")
axes[1].set_xlabel("Crop Year")
axes[1].set_ylabel("Ratio")
axes[1].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "processing_and_stock_coverage.png", dpi=150)
plt.close()
print("\n图表已保存至 outputs/figures/processing_and_stock_coverage.png")