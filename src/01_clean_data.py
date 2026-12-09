from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 计量单位换算常数
# 1 英亩 = 4046.8564224 m^2, 1 亩 = 10000/15 m^2 (~666.6667 m^2)
ACRE_TO_MU = 4046.8564224 / (10000.0 / 15.0)
KACRE_TO_MU = 1000.0 * ACRE_TO_MU

# 1 美担 (short cwt) = 100 lbs = 45.359237 kg = 0.045359237 吨
CWT_TO_KG = 45.359237
CWT_TO_TON = CWT_TO_KG / 1000.0
KCWT_TO_TON = 1000.0 * CWT_TO_TON  # 1,000 cwt = 45.359237 吨

# 单产换算: (cwt / acre) -> (ton / mu)
CWT_PER_ACRE_TO_TON_PER_MU = CWT_TO_TON / ACRE_TO_MU

# 美元兑人民币年均汇率（1 USD = X CNY），请按选定口径补全历年数值；未填年份保留 NaN
FX_CNY_PER_USD = {
    1949: 2.30,
    1950: 2.75,
    1951: 2.24,
    1952: 2.24,
    1953: 2.46,
    1954: 2.46,
    1955: 2.46,
    1956: 2.46,
    1957: 2.46,
    1958: 2.46,
    1959: 2.46,
    1960: 2.46,
    1961: 2.46,
    1962: 2.46,
    1963: 2.46,
    1964: 2.46,
    1965: 2.46,
    1966: 2.46,
    1967: 2.46,
    1968: 2.46,
    1969: 2.46,
    1970: 2.46,
    1971: 2.46,
    1972: 2.27,
    1973: 1.99,
    1974: 1.96,
    1975: 1.86,
    1976: 1.94,
    1977: 1.86,
    1978: 1.68,
    1979: 1.55,
    1980: 1.4984,
    1981: 1.7051,
    1982: 1.8925,
    1983: 1.9757,
    1984: 2.3270,
    1985: 2.9366,
    1986: 3.4528,
    1987: 3.7221,
    1988: 3.7221,
    1989: 3.7651,
    1990: 4.7832,
    1991: 5.3234,
    1992: 5.5146,
    1993: 5.7620,
    1994: 8.6187,
    1995: 8.3514,
    1996: 8.3142,
    1997: 8.2898,
    1998: 8.2791,
    1999: 8.2783,
    2000: 8.2784,
    2001: 8.2770,
    2002: 8.2770,
    2003: 8.2770,
    2004: 8.2768,
    2005: 8.1917,
    2006: 7.9718,
    2007: 7.6040,
}


def to_num(series: pd.Series) -> pd.Series:
    """将带空格或 '--' 的字符串安全转为数值"""
    cleaned = (
        series.astype(str)
        .str.strip()
        .replace({"": np.nan, "--": np.nan, "nan": np.nan, "None": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_table001() -> pd.DataFrame:
    """解析 Table001.xls 并换算为中制单位（面积: 亩, 单产: 吨/亩, 重量: 吨, 价格/金额: 人民币元）"""
    xls = pd.ExcelFile(RAW_DIR / "Table001.xls")
    sheet_name = "TAB01US_8107" if "TAB01US_8107" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(RAW_DIR / "Table001.xls", sheet_name=sheet_name)
    col0 = df.iloc[:, 0].astype(str).str.strip()

    markers = {
        "Winter": col0[col0 == "Winter:"].index[0],
        "Spring": col0[col0 == "Spring:"].index[0],
        "Summer": col0[col0 == "Summer:"].index[0],
        "Fall": col0[col0 == "Fall:"].index[0],
        "Total": col0[col0.str.startswith("Table 1--United States potatoes:Total")].index[0],
    }
    sorted_markers = sorted(markers.items(), key=lambda x: x[1])

    col_map = {
        0: "year_raw",
        2: "planted_1k_acres",
        4: "harvested_1k_acres",
        6: "yield_cwt_per_acre",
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

        row_dict = {
            name: sub.iloc[:, c_idx] for c_idx, name in col_map.items() if c_idx < sub.shape[1]
        }
        part = pd.DataFrame(row_dict)
        part["year"] = pd.to_numeric(part["year_raw"].astype(str).str.strip(), errors="coerce")
        part = part.dropna(subset=["year"]).copy()
        part["year"] = part["year"].astype(int)
        part["season"] = season

        for c in part.columns:
            if c not in {"year_raw", "year", "season"}:
                part[c] = to_num(part[c])

        records.append(part.drop(columns=["year_raw"]))

    raw_clean = pd.concat(records, ignore_index=True)

    out = pd.DataFrame({
        "year": raw_clean["year"],
        "season": raw_clean["season"],
        "planted_mu": raw_clean["planted_1k_acres"] * KACRE_TO_MU,
        "harvested_mu": raw_clean["harvested_1k_acres"] * KACRE_TO_MU,
        "yield_ton_per_mu": raw_clean["yield_cwt_per_acre"] * CWT_PER_ACRE_TO_TON_PER_MU,
        "production_ton": raw_clean["production_1k_cwt"] * KCWT_TO_TON,
        "seed_use_ton": raw_clean["seed_use_1k_cwt"] * KCWT_TO_TON,
        "seed_feed_home_ton": raw_clean["seed_feed_home_1k_cwt"] * KCWT_TO_TON,
        "shrink_loss_ton": raw_clean["shrink_loss_1k_cwt"] * KCWT_TO_TON,
        "sold_ton": raw_clean["sold_1k_cwt"] * KCWT_TO_TON,
    })

    out["harvest_ratio"] = out["harvested_mu"] / out["planted_mu"]
    out["shrink_loss_rate"] = out["shrink_loss_ton"] / out["production_ton"]
    out["sold_share"] = out["sold_ton"] / out["production_ton"]

    out["fx_cny_per_usd"] = out["year"].map(FX_CNY_PER_USD)
    out["price_cny_per_ton"] = (raw_clean["price_per_cwt"] / CWT_TO_TON) * out["fx_cny_per_usd"]
    out["val_production_cny"] = (raw_clean["val_production_1k_usd"] * 1000.0) * out["fx_cny_per_usd"]
    out["val_sales_cny"] = (raw_clean["val_sales_1k_usd"] * 1000.0) * out["fx_cny_per_usd"]

    out.to_csv(OUT_DIR / "clean_table001_production_disposition.csv", index=False)
    print(f"[Table001] 清洗完成（单位: 亩, 吨/亩, 吨, 人民币元），共 {len(out)} 行")
    return out


def clean_table066():
    """解析 Table066.xls 各州 1 月 1 日秋薯库存并换算为吨"""
    xls = pd.ExcelFile(RAW_DIR / "Table066.xls")
    sheet_name = "TAB66_81407" if "TAB66_81407" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(RAW_DIR / "Table066.xls", sheet_name=sheet_name)

    data = df.iloc[6:].copy()
    data["crop_year"] = pd.to_numeric(data.iloc[:, 0].astype(str).str.strip(), errors="coerce")
    data = data.dropna(subset=["crop_year"]).copy()
    data["crop_year"] = data["crop_year"].astype(int)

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

    wide_raw = pd.DataFrame({"crop_year": data["crop_year"]})
    for c_idx, name in state_col_map.items():
        if c_idx < data.shape[1]:
            wide_raw[name] = to_num(data.iloc[:, c_idx])

    wide_ton = pd.DataFrame({"crop_year": wide_raw["crop_year"]})
    for col in wide_raw.columns:
        if col == "crop_year":
            continue
        new_col = "reported_total_ton" if col == "Reported_Total_1k_cwt" else f"{col}_ton"
        wide_ton[new_col] = wide_raw[col] * KCWT_TO_TON

    wide_ton.to_csv(OUT_DIR / "clean_table066_jan1_stocks_wide.csv", index=False)

    state_ton_cols = [c for c in wide_ton.columns if c not in {"crop_year", "reported_total_ton"}]
    long_ton = wide_ton.melt(
        id_vars=["crop_year", "reported_total_ton"],
        value_vars=state_ton_cols,
        var_name="state_ton_col",
        value_name="stocks_jan1_ton",
    )
    long_ton["state"] = long_ton["state_ton_col"].str.replace("_ton$", "", regex=True)
    long_ton["state_share_of_total"] = long_ton["stocks_jan1_ton"] / long_ton["reported_total_ton"]
    long_ton = long_ton[
        ["crop_year", "state", "stocks_jan1_ton", "reported_total_ton", "state_share_of_total"]
    ]
    long_ton.to_csv(OUT_DIR / "clean_table066_jan1_stocks_long.csv", index=False)
    print(f"[Table066] 清洗完成（单位: 吨），长表共 {len(long_ton)} 行")
    return wide_ton, long_ton


def clean_table074() -> pd.DataFrame:
    """解析 Table074.xls 加工用途分阶段/分月消耗量并换算为吨"""
    xls = pd.ExcelFile(RAW_DIR / "Table074.xls")
    sheet_name = "TAB74_82307" if "TAB74_82307" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(RAW_DIR / "Table074.xls", sheet_name=sheet_name)

    data = df.iloc[8:].copy()
    data["crop_year_str"] = data.iloc[:, 0].astype(str).str.strip()
    data = data[data["crop_year_str"].str.match(r"^\d{4}/\d{2}$")].copy()

    proc_col_map = {
        2: "processed_through_dec1_1k_cwt",
        4: "proc_dec_1k_cwt",
        5: "proc_jan_1k_cwt",
        6: "proc_feb_1k_cwt",
        7: "proc_mar_1k_cwt",
        8: "proc_apr_1k_cwt",
        9: "proc_may_1k_cwt",
        11: "proc_other_months_1k_cwt",
        13: "proc_entire_season_1k_cwt",
    }

    raw_part = pd.DataFrame({"crop_year": data["crop_year_str"]})
    for c_idx, name in proc_col_map.items():
        if c_idx < data.shape[1]:
            raw_part[name] = to_num(data.iloc[:, c_idx])

    out = pd.DataFrame({
        "crop_year": raw_part["crop_year"],
        "start_year": raw_part["crop_year"].str.slice(0, 4).astype(int),
    })
    for col in raw_part.columns:
        if col == "crop_year":
            continue
        new_col = col.replace("_1k_cwt", "_ton")
        out[new_col] = raw_part[col] * KCWT_TO_TON

    out["share_through_dec1"] = out["processed_through_dec1_ton"] / out["proc_entire_season_ton"]
    out["post_dec1_total_ton"] = out["proc_entire_season_ton"] - out["processed_through_dec1_ton"]

    out.to_csv(OUT_DIR / "clean_table074_processing_use.csv", index=False)
    print(f"[Table074] 清洗完成（单位: 吨），共 {len(out)} 行")
    return out


if __name__ == "__main__":
    clean_table001()
    clean_table066()
    clean_table074()