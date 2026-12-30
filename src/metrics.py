"""TOPIX リターン分解・ボラティリティ・リバーサル指標算出モジュール.

Audibility First Policy に基づき，以下の4フェーズで構成する．
  Phase 1: データ適格性フラグ判定（レコード削除なし）
  Phase 2: 対数・単純収益率の夜間（ON）／日中（ID）分解およびレンジ指標算出
  Phase 3: フラグ併用によるローリング分散分解・ボラティリティ算出
  Phase 4: 翌日リターン接続・リバーサル指標・統計的閾値フラグ付与
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    ANNUALIZATION_FACTOR,
    BOJ_SHOCK_REF_START,
    CASE_STUDY_WINDOWS,
    EXTREME_ABS_THRESHOLDS,
    EXTREME_QUANTILES,
    EXTREME_Z_THRESHOLDS,
    EXTREME_Z_WINDOW,
    ROLLING_WINDOWS,
)


def _flag_eligibility(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Phase 1: 価格データと営業日の適格性フラグを付与する."""
    df = raw_df.copy()

    ohlc_cols = ["OpenPrice", "HighPrice", "LowPrice", "ClosePrice"]
    df["has_topix_record"] = df[ohlc_cols].notna().any(axis=1)
    df["has_complete_ohlc"] = df[ohlc_cols].notna().all(axis=1)
    df["has_positive_ohlc"] = (
        df["has_complete_ohlc"]
        & (df["OpenPrice"] > 0)
        & (df["HighPrice"] > 0)
        & (df["LowPrice"] > 0)
        & (df["ClosePrice"] > 0)
    )
    df["has_consistent_ohlc"] = (
        df["has_positive_ohlc"]
        & (df["LowPrice"] <= df["OpenPrice"])
        & (df["LowPrice"] <= df["ClosePrice"])
        & (df["HighPrice"] >= df["OpenPrice"])
        & (df["HighPrice"] >= df["ClosePrice"])
    )
    df["is_business_day"] = df["HolidayDivision"].isin([1, 2])
    df["is_eligible_price"] = df["is_business_day"] & df["has_positive_ohlc"]

    reasons = np.where(
        ~df["has_topix_record"],
        "MISSING_TOPIX_RECORD",
        np.where(
            ~df["is_business_day"],
            "NON_BUSINESS_DAY",
            np.where(
                ~df["has_complete_ohlc"],
                "INCOMPLETE_OHLC",
                np.where(
                    ~df["has_positive_ohlc"],
                    "NON_POSITIVE_OHLC",
                    np.where(
                        ~df["has_consistent_ohlc"],
                        "OK_WITH_OHLC_INCONSISTENCY",
                        "OK",
                    ),
                ),
            ),
        ),
    )
    df["price_exclusion_reason"] = reasons

    # 暦・半期ラベル（Yearが欠損の場合に備えDateから補完）
    year_series = df["Date"].dt.year
    half_series = np.where(df["Date"].dt.month <= 6, "H1", "H2")
    df["calendar_year"] = year_series
    df["half_year"] = year_series.astype(str) + "-" + half_series

    return df


def _compute_return_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 2: 適格レコード連鎖による夜間・日中リターン分解とレンジ指標を算出する."""
    out = df.copy()
    elig_mask = out["is_eligible_price"]
    elig = out.loc[elig_mask, ["Date", "BusinessDaySeq", "OpenPrice", "HighPrice", "LowPrice", "ClosePrice"]].copy()

    # 前適格営業日の参照
    elig["prev_eligible_date"] = elig["Date"].shift(1)
    elig["prev_eligible_close"] = elig["ClosePrice"].shift(1)
    elig["prev_bday_seq"] = elig["BusinessDaySeq"].shift(1)
    elig["calendar_gap_days"] = (elig["Date"] - elig["prev_eligible_date"]).dt.days
    elig["business_day_gap"] = elig["BusinessDaySeq"] - elig["prev_bday_seq"]

    # 対数収益率（厳密加法分解: log_ret_cc = log_ret_on + log_ret_id）
    elig["log_ret_cc"] = np.log(elig["ClosePrice"] / elig["prev_eligible_close"])
    elig["log_ret_on"] = np.log(elig["OpenPrice"] / elig["prev_eligible_close"])
    elig["log_ret_id"] = np.log(elig["ClosePrice"] / elig["OpenPrice"])
    elig["log_ret_identity_diff"] = elig["log_ret_cc"] - (elig["log_ret_on"] + elig["log_ret_id"])

    # 単純収益率（ケーススタディおよび直感比較用）
    elig["simple_ret_cc"] = elig["ClosePrice"] / elig["prev_eligible_close"] - 1.0
    elig["simple_ret_on"] = elig["OpenPrice"] / elig["prev_eligible_close"] - 1.0
    elig["simple_ret_id"] = elig["ClosePrice"] / elig["OpenPrice"] - 1.0

    # ザラ場レンジおよび Parkinson 推定量
    elig["log_range_hl"] = np.log(elig["HighPrice"] / elig["LowPrice"])
    elig["parkinson_var_daily"] = (elig["log_range_hl"] ** 2) / (4.0 * np.log(2.0))
    elig["parkinson_vol_daily"] = np.sqrt(elig["parkinson_var_daily"])
    elig["intraday_efficiency_ratio"] = np.where(
        elig["log_range_hl"] > 0,
        np.abs(elig["log_ret_id"]) / elig["log_range_hl"],
        np.nan,
    )

    # 単日ベースの夜間／日中寄与シェア
    denom_abs = np.abs(elig["log_ret_on"]) + np.abs(elig["log_ret_id"])
    denom_sq = (elig["log_ret_on"] ** 2) + (elig["log_ret_id"] ** 2)
    elig["abs_on_share_day"] = np.where(denom_abs > 0, np.abs(elig["log_ret_on"]) / denom_abs, np.nan)
    elig["sq_on_share_day"] = np.where(denom_sq > 0, (elig["log_ret_on"] ** 2) / denom_sq, np.nan)
    elig["dominant_driver_day"] = np.where(
        elig["log_ret_cc"].isna(),
        None,
        np.where(
            np.abs(elig["log_ret_on"]) > np.abs(elig["log_ret_id"]),
            "Overnight",
            np.where(np.abs(elig["log_ret_id"]) > np.abs(elig["log_ret_on"]), "Intraday", "Tie"),
        ),
    )

    new_cols = [
        "prev_eligible_date",
        "prev_eligible_close",
        "calendar_gap_days",
        "business_day_gap",
        "log_ret_cc",
        "log_ret_on",
        "log_ret_id",
        "log_ret_identity_diff",
        "simple_ret_cc",
        "simple_ret_on",
        "simple_ret_id",
        "log_range_hl",
        "parkinson_var_daily",
        "parkinson_vol_daily",
        "intraday_efficiency_ratio",
        "abs_on_share_day",
        "sq_on_share_day",
        "dominant_driver_day",
    ]
    for col in new_cols:
        out[col] = np.nan if col not in ("prev_eligible_date", "dominant_driver_day") else None
        out.loc[elig.index, col] = elig[col]

    out["prev_eligible_date"] = pd.to_datetime(out["prev_eligible_date"])
    out["is_eligible_return"] = out["is_eligible_price"] & out["log_ret_cc"].notna()
    out["return_exclusion_reason"] = np.where(
        out["is_eligible_return"],
        "OK",
        np.where(
            ~out["is_eligible_price"],
            out["price_exclusion_reason"],
            "FIRST_ELIGIBLE_RECORD_NO_PREV_CLOSE",
        ),
    )

    return out


def _compute_rolling_variance_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 3: 適格リターン行のみでローリング分散分解を算出し全行へ戻す."""
    out = df.copy()
    mask = out["is_eligible_return"]
    sub = out.loc[mask, ["log_ret_cc", "log_ret_on", "log_ret_id", "parkinson_var_daily"]].copy()

    ann_sqrt = np.sqrt(ANNUALIZATION_FACTOR)

    for w in ROLLING_WINDOWS:
        var_cc = sub["log_ret_cc"].rolling(window=w, min_periods=w).var(ddof=1)
        var_on = sub["log_ret_on"].rolling(window=w, min_periods=w).var(ddof=1)
        var_id = sub["log_ret_id"].rolling(window=w, min_periods=w).var(ddof=1)
        cov_on_id = sub["log_ret_on"].rolling(window=w, min_periods=w).cov(sub["log_ret_id"], ddof=1)
        cov2_on_id = 2.0 * cov_on_id
        corr_on_id = sub["log_ret_on"].rolling(window=w, min_periods=w).corr(sub["log_ret_id"])

        vol_cc_ann = np.sqrt(var_cc) * ann_sqrt
        vol_on_ann = np.sqrt(var_on) * ann_sqrt
        vol_id_ann = np.sqrt(var_id) * ann_sqrt
        parkinson_vol_ann = np.sqrt(
            sub["parkinson_var_daily"].rolling(window=w, min_periods=w).mean() * ANNUALIZATION_FACTOR
        )

        var_share_on = np.where(var_cc > 0, var_on / var_cc, np.nan)
        var_share_id = np.where(var_cc > 0, var_id / var_cc, np.nan)
        var_share_cov2 = np.where(var_cc > 0, cov2_on_id / var_cc, np.nan)
        var_ratio_on_to_id = np.where(var_id > 0, var_on / var_id, np.nan)
        indep_denom = var_on + var_id
        indep_var_share_on = np.where(indep_denom > 0, var_on / indep_denom, np.nan)

        rolling_cols = {
            f"vol_cc_{w}d_ann": vol_cc_ann,
            f"vol_on_{w}d_ann": vol_on_ann,
            f"vol_id_{w}d_ann": vol_id_ann,
            f"parkinson_vol_{w}d_ann": parkinson_vol_ann,
            f"var_cc_{w}d": var_cc,
            f"var_on_{w}d": var_on,
            f"var_id_{w}d": var_id,
            f"cov2_on_id_{w}d": cov2_on_id,
            f"var_share_on_{w}d": var_share_on,
            f"var_share_id_{w}d": var_share_id,
            f"var_share_cov2_{w}d": var_share_cov2,
            f"var_ratio_on_to_id_{w}d": var_ratio_on_to_id,
            f"indep_var_share_on_{w}d": indep_var_share_on,
            f"corr_on_id_{w}d": corr_on_id,
        }
        for col, vals in rolling_cols.items():
            out[col] = np.nan
            out.loc[sub.index, col] = vals

    return out


def _compute_next_day_and_extreme_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 4: 翌営業日リターン・リバーサル指標および統計的閾値フラグを付与する."""
    out = df.copy()
    mask = out["is_eligible_return"]
    sub = out.loc[
        mask,
        [
            "Date",
            "BusinessDaySeq",
            "log_ret_cc",
            "log_ret_on",
            "log_ret_id",
            "simple_ret_cc",
            "simple_ret_on",
            "simple_ret_id",
        ],
    ].copy()

    # 翌適格営業日（t+1）の参照
    sub["next_eligible_date"] = sub["Date"].shift(-1)
    sub["next_bday_gap"] = sub["BusinessDaySeq"].shift(-1) - sub["BusinessDaySeq"]
    sub["next_log_ret_cc"] = sub["log_ret_cc"].shift(-1)
    sub["next_log_ret_on"] = sub["log_ret_on"].shift(-1)
    sub["next_log_ret_id"] = sub["log_ret_id"].shift(-1)
    sub["next_simple_ret_cc"] = sub["simple_ret_cc"].shift(-1)
    sub["next_simple_ret_on"] = sub["simple_ret_on"].shift(-1)
    sub["next_simple_ret_id"] = sub["simple_ret_id"].shift(-1)

    # 符号反転（リバーサル）指標
    # R_rev = -sign(r_CC,t) * r_k,t+1  (>0 なら前日と逆方向＝逆張り， <0 なら同方向＝継続)
    day_sign = np.sign(sub["log_ret_cc"])
    sub["day_sign_cc"] = day_sign
    valid_sign = day_sign != 0

    for suffix in ("cc", "on", "id"):
        next_col = f"next_log_ret_{suffix}"
        rev_col = f"rev_ret_next_{suffix}"
        flag_col = f"is_rev_next_{suffix}"
        ratio_col = f"rev_ratio_next_{suffix}"

        sub[rev_col] = np.where(valid_sign, -day_sign * sub[next_col], np.nan)
        sub[flag_col] = np.where(sub[rev_col].notna(), sub[rev_col] > 0, np.nan)
        sub[ratio_col] = np.where(
            np.abs(sub["log_ret_cc"]) > 1e-8,
            -sub[next_col] / sub["log_ret_cc"],
            np.nan,
        )

    # 先読みバイアスなしのローリング標準偏差（前日t-1までのW日）と z スコア
    lag_std = (
        sub["log_ret_cc"]
        .rolling(window=EXTREME_Z_WINDOW, min_periods=EXTREME_Z_WINDOW)
        .std(ddof=1)
        .shift(1)
    )
    sub["lag_vol_cc_60d_daily"] = lag_std
    sub["z_score_cc_60d"] = np.where(lag_std > 0, sub["log_ret_cc"] / lag_std, np.nan)

    # 絶対リターン閾値フラグ
    for thr in EXTREME_ABS_THRESHOLDS:
        pct_lbl = int(round(thr * 100))
        sub[f"flag_abs_ge_{pct_lbl}pct"] = np.abs(sub["log_ret_cc"]) >= thr
        sub[f"flag_drop_le_m{pct_lbl}pct"] = sub["log_ret_cc"] <= -thr
        sub[f"flag_rally_ge_p{pct_lbl}pct"] = sub["log_ret_cc"] >= thr

    # ローリングzスコア閾値フラグ（先読みなし）
    for z_thr in EXTREME_Z_THRESHOLDS:
        z_lbl = str(z_thr).replace(".", "_")
        z_valid = sub["z_score_cc_60d"].notna()
        sub[f"flag_z_ge_{z_lbl}"] = z_valid & (np.abs(sub["z_score_cc_60d"]) >= z_thr)
        sub[f"flag_z_drop_le_m{z_lbl}"] = z_valid & (sub["z_score_cc_60d"] <= -z_thr)
        sub[f"flag_z_rally_ge_p{z_lbl}"] = z_valid & (sub["z_score_cc_60d"] >= z_thr)

    # 全期間分位点フラグ（監査用にカットオフ値も列として記録）
    for q in EXTREME_QUANTILES:
        q_lbl = f"{int(round(q * 100)):02d}"
        q_low = float(sub["log_ret_cc"].quantile(q))
        q_high = float(sub["log_ret_cc"].quantile(1.0 - q))
        sub[f"cutoff_q{q_lbl}_low"] = q_low
        sub[f"cutoff_q{q_lbl}_high"] = q_high
        sub[f"flag_q{q_lbl}_drop"] = sub["log_ret_cc"] <= q_low
        sub[f"flag_q{q_lbl}_rally"] = sub["log_ret_cc"] >= q_high
        sub[f"flag_q{q_lbl}_tail"] = sub[f"flag_q{q_lbl}_drop"] | sub[f"flag_q{q_lbl}_rally"]

    # 元 DataFrame 全行へ写像
    cols_to_attach = [c for c in sub.columns if c not in out.columns]
    for col in cols_to_attach:
        if col.startswith("flag_"):
            out[col] = False
            out.loc[sub.index, col] = sub[col].astype(bool)
        elif col == "next_eligible_date":
            out[col] = pd.NaT
            out.loc[sub.index, col] = sub[col]
        else:
            out[col] = np.nan
            out.loc[sub.index, col] = sub[col]

    out["is_eligible_next_day"] = out["is_eligible_return"] & out["next_log_ret_cc"].notna()

    # 参考レジーム・イベントラベル
    boj_ref_dt = pd.Timestamp(BOJ_SHOCK_REF_START)
    out["regime_boj_ref"] = np.where(
        out["Date"] < boj_ref_dt,
        "Pre_BOJ (<=2024-07-31)",
        "Post_BOJ (>=2024-08-01)",
    )

    event_label = pd.Series("Other", index=out.index)
    for name, (start_s, end_s) in CASE_STUDY_WINDOWS.items():
        in_win = (out["Date"] >= pd.Timestamp(start_s)) & (out["Date"] <= pd.Timestamp(end_s))
        event_label = np.where(in_win, name, event_label)
    out["event_window"] = event_label

    return out


def build_audit_panel(raw_df: pd.DataFrame) -> pd.DataFrame:
    """全フェーズを実行して監査可能な全行パネルを構築する."""
    df = _flag_eligibility(raw_df)
    df = _compute_return_decomposition(df)
    df = _compute_rolling_variance_decomposition(df)
    df = _compute_next_day_and_extreme_flags(df)
    return df
