#!/usr/bin/python
# -*- coding: UTF-8 -*-

from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def to_num(series):
    """将带空格或 '--' 的字符串安全转为数值"""
    cleaned = (
        series.astype(str)
        .str.strip()
        .replace({"": np.nan, "--": np.nan, "nan": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_table001():
    """解析 Table001.xls 中的 Winter / Spring / Summer / Fall / Total 五个分块"""
    df = pd.read_excel(RAW_DIR / "Table001.xls", sheet_name="TAB01US_8107")
    col0 = df.iloc[:, 0].astype(str).str.strip()

    markers = {
        "Winter": col0[col0 == "Winter:"].index[0],
        "Spring": col0[col0 == "Spring:"].index[0],
        "Summer": col0[col0 == "Summer:"].index[0],
        "Fall": col0[col0 == "Fall:"].index[0],
        "Total": col0[col0.str.startswith("Table 1--United States potatoes:Total")].index[0],
    }
    sorted_markers = sorted(markers.items(), key=lambda x: x[1])

    # 关键修复：年份在第 0 列
    col_map = {
        0: "year_raw",
        2: "planted_1k_acres",
        4: "harvested_1k_acres",
        6: "yield_cwt",
        7: "production_1k_cwt",
        9: "seed_use_1k_cwt",
        11: "seed_feed_home_1k_cwt",
        13: "shrink_loss_1k_cwt",
        15: "sold_1k_cwt",
        17: "price_per_cwt",
        19: "val_production_1k_usd",
        21: "val_sales_1k_usd",
    }

    records = []
    for idx, (season, start_row) in enumerate(sorted_markers):
        end_row = sorted_markers[idx + 1][1] if idx + 1 < len(sorted_markers) else len(df)
        sub = df.iloc[start_row + 1 : end_row].copy()

        row_dict = {}
        for c_idx, name in col_map.items():
            if c_idx < sub.shape[1]:
                row_dict[name] = sub.iloc[:, c_idx]

        part = pd.DataFrame(row_dict)
        part["year"] = pd.to_numeric(
            part["year_raw"].astype(str).str.strip(), errors="coerce"
        )
        part = part.dropna(subset=["year"]).copy()
        part["year"] = part["year"].astype(int)
        part["season"] = season

        num_cols = [c for c in part.columns if c not in {"year_raw", "year", "season"}]
        for c in num_cols:
            part[c] = to_num(part[c])

        records.append(part.drop(columns=["year_raw"]))

    clean_df = pd.concat(records, ignore_index=True)

    clean_df["harvest_ratio"] = clean_df["harvested_1k_acres"] / clean_df["planted_1k_acres"]
    clean_df["shrink_loss_rate"] = clean_df["shrink_loss_1k_cwt"] / clean_df["production_1k_cwt"]
    clean_df["sold_share"] = clean_df["sold_1k_cwt"] / clean_df["production_1k_cwt"]

    clean_df.to_csv(OUT_DIR / "clean_table001_production_disposition.csv", index=False)
    print(f"[Table001] 清洗完成，共 {len(clean_df)} 行，保存至 clean_table001_production_disposition.csv")
    return clean_df

def clean_table066():
    """解析 Table066.xls 各州 1 月 1 日秋薯库存（宽转长，保留汇总列）"""
    df = pd.read_excel(RAW_DIR / "Table066.xls", sheet_name="TAB66_81407")
    # 第 6 行起为作物年度数据，第 0 列为 crop_year
    data = df.iloc[6:].copy()
    data["crop_year"] = pd.to_numeric(
        data.iloc[:, 0].astype(str).str.strip(), errors="coerce"
    )
    data = data.dropna(subset=["crop_year"]).copy()
    data["crop_year"] = data["crop_year"].astype(int)

    # 根据表头位置映射主要州与合计列（建议打开原始表核对个别合并/停报脚注）
    state_col_map = {
        2: "California",
        4: "Colorado",
        5: "Idaho",
        7: "Maine",
        8: "Michigan",
        9: "Minnesota",
        11: "Montana",
        13: "Nebraska",
        14: "NY_LongIsland",
        16: "NY_Upstate",
        18: "North_Dakota",
        20: "Ohio",
        22: "Oregon",
        24: "Pennsylvania",
        26: "Washington",
        27: "Wisconsin",
        29: "Reported_Total_1k_cwt",
    }

    wide_clean = pd.DataFrame({"crop_year": data["crop_year"]})
    for c_idx, col_name in state_col_map.items():
        if c_idx < data.shape[1]:
            wide_clean[col_name] = to_num(data.iloc[:, c_idx])

    wide_clean.to_csv(OUT_DIR / "clean_table066_jan1_stocks_wide.csv", index=False)

    state_cols = [c for c in wide_clean.columns if c not in {"crop_year", "Reported_Total_1k_cwt"}]
    long_df = wide_clean.melt(
        id_vars=["crop_year", "Reported_Total_1k_cwt"],
        value_vars=state_cols,
        var_name="state",
        value_name="stocks_jan1_1k_cwt",
    )
    long_df["state_share_of_total"] = (
        long_df["stocks_jan1_1k_cwt"] / long_df["Reported_Total_1k_cwt"]
    )
    long_df.to_csv(OUT_DIR / "clean_table066_jan1_stocks_long.csv", index=False)
    print(f"[Table066] 清洗完成，长表共 {len(long_df)} 行，保存至 clean_table066_jan1_stocks_long.csv")
    return wide_clean, long_df


def clean_table074():
    """解析 Table074.xls 加工用途分阶段/分月消耗量"""
    df = pd.read_excel(RAW_DIR / "Table074.xls", sheet_name="TAB74_82307")
    data = df.iloc[8:].copy()
    data["crop_year_str"] = data.iloc[:, 0].astype(str).str.strip()
    # 过滤出形如 1971/72 的作物年度行
    data = data[data["crop_year_str"].str.match(r"^\d{4}/\d{2}$")].copy()

    proc_col_map = {
        2: "processed_through_dec1",
        4: "proc_dec",
        5: "proc_jan",
        6: "proc_feb",
        7: "proc_mar",
        8: "proc_apr",
        9: "proc_may",
        11: "proc_other_months",
        13: "proc_entire_season",
    }

    out = pd.DataFrame({"crop_year": data["crop_year_str"]})
    # 提取起始年份便于和按单一年份统计的表对齐（需注意跨年口径）
    out["start_year"] = out["crop_year"].str.slice(0, 4).astype(int)

    for c_idx, col_name in proc_col_map.items():
        if c_idx < data.shape[1]:
            out[col_name] = to_num(data.iloc[:, c_idx])

    out["share_through_dec1"] = out["processed_through_dec1"] / out["proc_entire_season"]
    out["post_dec1_total"] = out["proc_entire_season"] - out["processed_through_dec1"]

    out.to_csv(OUT_DIR / "clean_table074_processing_use.csv", index=False)
    print(f"[Table074] 清洗完成，共 {len(out)} 行，保存至 clean_table074_processing_use.csv")
    return out


if __name__ == "__main__":
    clean_table001()
    clean_table066()
    clean_table074()