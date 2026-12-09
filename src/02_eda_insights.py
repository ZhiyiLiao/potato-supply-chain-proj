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
long66 = pd.read_csv(PROC_DIR / "clean_table066_jan1_stocks_long.csv")
t074 = pd.read_csv(PROC_DIR / "clean_table074_processing_use.csv")

# 1. 核查 Table066 各州非空年份与汇总差异（单位：吨）
state_ton_cols = [c for c in wide66.columns if c not in {"crop_year", "reported_total_ton"}]
wide66["sum_of_listed_states_ton"] = wide66[state_ton_cols].sum(axis=1, skipna=True)
wide66["diff_total_vs_sum_ton"] = wide66["reported_total_ton"] - wide66["sum_of_listed_states_ton"]

print("=== Table066 汇总差异非零的年份（吨，前15条） ===")
diff_rows = wide66[wide66["diff_total_vs_sum_ton"].abs() > 1e-3][
    ["crop_year", "reported_total_ton", "sum_of_listed_states_ton", "diff_total_vs_sum_ton"]
]
print(diff_rows.head(15).to_string(index=False))

# 2. 构建“1月1日库存 vs 12月1日后加工量”的库存覆盖比指标
df_stock_proc = (
    wide66[["crop_year", "reported_total_ton", "Idaho_ton", "Washington_ton"]]
    .merge(
        t074[["start_year", "crop_year", "post_dec1_total_ton", "proc_entire_season_ton"]],
        left_on="crop_year",
        right_on="start_year",
        how="inner",
        suffixes=("_stock", "_proc"),
    )
)
df_stock_proc["stock_to_post_dec1_proc"] = (
    df_stock_proc["reported_total_ton"] / df_stock_proc["post_dec1_total_ton"]
)

print("\n=== 库存/12月1日后加工量 比值最低的 5 个年份（相对偏紧） ===")
print(
    df_stock_proc.nsmallest(5, "stock_to_post_dec1_proc")[
        ["crop_year_stock", "reported_total_ton", "post_dec1_total_ton", "stock_to_post_dec1_proc"]
    ]
    .round(3)
    .to_string(index=False)
)

print("\n=== 库存/12月1日后加工量 比值最高的 5 个年份（相对宽松） ===")
print(
    df_stock_proc.nlargest(5, "stock_to_post_dec1_proc")[
        ["crop_year_stock", "reported_total_ton", "post_dec1_total_ton", "stock_to_post_dec1_proc"]
    ]
    .round(3)
    .to_string(index=False)
)

# 3. 抽查秋薯人民币均价（元/吨）与单产（吨/亩）
fall_t001 = t001[t001["season"] == "Fall"].copy()
print("\n=== 秋薯单产（吨/亩）与人民币均价（元/吨，1994年后）概况 ===")
print(
    fall_t001[fall_t001["year"] >= 1994][
        ["year", "yield_ton_per_mu", "production_ton", "shrink_loss_rate", "price_cny_per_ton"]
    ]
    .describe()
    .round(2)
)

# 4. 绘制各月加工分布（万吨）与库存覆盖比时序图
month_cols = [
    "proc_dec_ton",
    "proc_jan_ton",
    "proc_feb_ton",
    "proc_mar_ton",
    "proc_apr_ton",
    "proc_may_ton",
]
month_labels = ["Dec", "Jan", "Feb", "Mar", "Apr", "May"]

month_long = t074.melt(
    id_vars=["crop_year"],
    value_vars=month_cols,
    var_name="month",
    value_name="proc_ton",
)
month_long["proc_10k_ton"] = month_long["proc_ton"] / 10000.0

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

# sns.boxplot(
#     data=month_long,
#     x="month",
#     y="proc_10k_ton",
#     order=month_cols,
#     ax=axes[0],
#     color="#4c72b0",
# )
# axes[0].set_xticklabels(month_labels)
# axes[0].set_title("Monthly Processing Distribution (10,000 Tons)")
# axes[0].set_xlabel("Month")
# axes[0].set_ylabel("Processed Volume (10,000 Tons)")


# 只保留非零值用于观察“有统计记录年份”的各月加工分布
month_long_nz = month_long[month_long["proc_ton"] > 0].copy()

sns.boxplot(
    data=month_long_nz,
    x="month",
    y="proc_10k_ton",
    order=month_cols,
    ax=axes[0],
    color="#2a9d8f",
)
axes[0].set_xticklabels(month_labels)
axes[0].set_title("Monthly Processing (Non-Zero Reporting Years, 10,000 Tons)")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Processed Volume (10,000 Tons)")




axes[1].plot(
    df_stock_proc["crop_year_stock"],
    df_stock_proc["stock_to_post_dec1_proc"],
    marker="o",
    markersize=4,
    linewidth=1.6,
    color="#2a9d8f",
)
axes[1].axhline(
    df_stock_proc["stock_to_post_dec1_proc"].mean(),
    color="tab:red",
    linestyle="--",
    label=f"Mean ({df_stock_proc['stock_to_post_dec1_proc'].mean():.2f})",
)
axes[1].set_title("Jan 1 Stocks / Post-Dec1 Processing Ratio")
axes[1].set_xlabel("Crop Year")
axes[1].set_ylabel("Coverage Ratio")
axes[1].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "processing_and_stock_coverage_ton.png", dpi=150)
plt.close()
print("\n图表已保存至 outputs/figures/processing_and_stock_coverage_ton.png")