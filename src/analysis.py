"""TOPIX ボラティリティ分散分解およびリバーサル統計分析モジュール."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None

from src.config import (
    ANNUALIZATION_FACTOR,
    BOJ_SHOCK_EX_AUG_START,
    BOJ_SHOCK_REF_START,
    CASE_STUDY_WINDOWS,
    PRE_BOJ_2Y_START,
    PRE_BOJ_END,
    TRUMP_SHOCK_REF_START,
)


def _two_sided_t_pvalue(t_stat: float, df: int) -> float:
    """両側t検定のp値を返す（scipy利用可能時は厳密値，未導入時は正規近似）."""
    if not np.isfinite(t_stat) or df <= 0:
        return np.nan
    if scipy_stats is not None:
        return float(2.0 * scipy_stats.t.sf(abs(t_stat), df))
    return float(math.erfc(abs(t_stat) / math.sqrt(2.0)))


def _two_sided_f_pvalue(f_stat: float, df1: int, df2: int) -> float:
    """両側F検定のp値を返す（scipy利用可能時のみ厳密値）."""
    if not np.isfinite(f_stat) or f_stat <= 0 or df1 <= 0 or df2 <= 0:
        return np.nan
    if scipy_stats is not None:
        cdf_val = float(scipy_stats.f.cdf(f_stat, df1, df2))
        return float(2.0 * min(cdf_val, 1.0 - cdf_val))
    return np.nan


def _levene_test(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Brown-Forsythe（中央値ベースLevene）検定を実行する."""
    if scipy_stats is not None and len(x) >= 3 and len(y) >= 3:
        res = scipy_stats.levene(x, y, center="median")
        return float(res.statistic), float(res.pvalue)
    return np.nan, np.nan


def compute_audit_summary(df: pd.DataFrame) -> pd.DataFrame:
    """データ母集団・欠損・恒等式誤差の監査サマリーを作成する."""
    elig_ret = df.loc[df["is_eligible_return"]]
    elig_next = df.loc[df["is_eligible_next_day"]]

    max_id_err = float(np.nanmax(np.abs(elig_ret["log_ret_identity_diff"]))) if len(elig_ret) > 0 else np.nan
    bday_gap_gt1 = int((elig_ret["business_day_gap"] > 1).sum())

    rows = [
        ("total_rows_fetched", int(len(df))),
        ("date_min", str(df["Date"].min().date()) if len(df) > 0 else ""),
        ("date_max", str(df["Date"].max().date()) if len(df) > 0 else ""),
        ("eligible_price_rows", int(df["is_eligible_price"].sum())),
        ("ineligible_price_rows", int((~df["is_eligible_price"]).sum())),
        ("missing_topix_on_bday", int((df["price_exclusion_reason"] == "MISSING_TOPIX_RECORD").sum())),
        ("non_business_day_rows", int((df["price_exclusion_reason"] == "NON_BUSINESS_DAY").sum())),
        ("ohlc_inconsistency_rows", int((df["price_exclusion_reason"] == "OK_WITH_OHLC_INCONSISTENCY").sum())),
        ("eligible_return_rows", int(len(elig_ret))),
        ("eligible_next_day_rows", int(len(elig_next))),
        ("business_day_gap_gt_1_count", bday_gap_gt1),
        ("max_abs_log_ret_identity_diff", max_id_err),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def _variance_decomp_row(sub: pd.DataFrame, label: str) -> dict[str, Any]:
    """指定サブセットのボラティリティおよび分散分解統計量を算出する."""
    n = len(sub)
    if n < 2:
        return {"group": label, "n_obs": n}

    r_cc = sub["log_ret_cc"].to_numpy(dtype=float)
    r_on = sub["log_ret_on"].to_numpy(dtype=float)
    r_id = sub["log_ret_id"].to_numpy(dtype=float)

    var_cc = float(np.var(r_cc, ddof=1))
    var_on = float(np.var(r_on, ddof=1))
    var_id = float(np.var(r_id, ddof=1))
    cov_on_id = float(np.cov(r_on, r_id, ddof=1)[0, 1])
    cov2 = 2.0 * cov_on_id
    corr_on_id = float(np.corrcoef(r_on, r_id)[0, 1]) if (var_on > 0 and var_id > 0) else np.nan

    ann_sqrt = math.sqrt(ANNUALIZATION_FACTOR)
    vol_cc_ann = math.sqrt(var_cc) * ann_sqrt
    vol_on_ann = math.sqrt(var_on) * ann_sqrt
    vol_id_ann = math.sqrt(var_id) * ann_sqrt
    parkinson_vol_ann = math.sqrt(float(sub["parkinson_var_daily"].mean()) * ANNUALIZATION_FACTOR)

    var_share_on = var_on / var_cc if var_cc > 0 else np.nan
    var_share_id = var_id / var_cc if var_cc > 0 else np.nan
    var_share_cov2 = cov2 / var_cc if var_cc > 0 else np.nan
    indep_var_share_on = var_on / (var_on + var_id) if (var_on + var_id) > 0 else np.nan
    var_ratio_on_id = var_on / var_id if var_id > 0 else np.nan

    # 平均絶対リターン・累積対数収益率
    mean_abs_cc = float(np.mean(np.abs(r_cc)))
    mean_abs_on = float(np.mean(np.abs(r_on)))
    mean_abs_id = float(np.mean(np.abs(r_id)))
    cum_log_cc = float(np.sum(r_cc))
    cum_log_on = float(np.sum(r_on))
    cum_log_id = float(np.sum(r_id))
    mean_eff_ratio = float(sub["intraday_efficiency_ratio"].mean())
    pct_days_on_dominant = float((sub["dominant_driver_day"] == "Overnight").mean())

    return {
        "group": label,
        "date_start": str(sub["Date"].min().date()),
        "date_end": str(sub["Date"].max().date()),
        "n_obs": n,
        "vol_cc_ann": vol_cc_ann,
        "vol_on_ann": vol_on_ann,
        "vol_id_ann": vol_id_ann,
        "parkinson_vol_ann": parkinson_vol_ann,
        "var_cc_daily_bp2": var_cc * 1e8,
        "var_on_daily_bp2": var_on * 1e8,
        "var_id_daily_bp2": var_id * 1e8,
        "cov2_on_id_daily_bp2": cov2 * 1e8,
        "var_share_on": var_share_on,
        "var_share_id": var_share_id,
        "var_share_cov2": var_share_cov2,
        "indep_var_share_on": indep_var_share_on,
        "var_ratio_on_to_id": var_ratio_on_id,
        "corr_on_id": corr_on_id,
        "mean_abs_cc": mean_abs_cc,
        "mean_abs_on": mean_abs_on,
        "mean_abs_id": mean_abs_id,
        "pct_days_on_dominant": pct_days_on_dominant,
        "mean_intraday_efficiency": mean_eff_ratio,
        "cum_log_ret_cc": cum_log_cc,
        "cum_log_ret_on": cum_log_on,
        "cum_log_ret_id": cum_log_id,
    }


def compute_variance_decomp_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """全期間・参考レジーム別・年次別・半期別の分散分解テーブルを作成する."""
    elig = df.loc[df["is_eligible_return"]].copy()

    # 1. 全期間および参考レジーム別
    regime_specs = [
        ("All_Sample", elig),
        ("Pre_BOJ_All (<=2024-07-31)", elig.loc[elig["Date"] <= pd.Timestamp(PRE_BOJ_END)]),
        (
            "Pre_BOJ_2Y (2022-08~2024-07)",
            elig.loc[
                (elig["Date"] >= pd.Timestamp(PRE_BOJ_2Y_START))
                & (elig["Date"] <= pd.Timestamp(PRE_BOJ_END))
            ],
        ),
        ("Post_BOJ_All (>=2024-08-01)", elig.loc[elig["Date"] >= pd.Timestamp(BOJ_SHOCK_REF_START)]),
        (
            "Post_BOJ_Ex_Aug2024 (>=2024-09-01)",
            elig.loc[elig["Date"] >= pd.Timestamp(BOJ_SHOCK_EX_AUG_START)],
        ),
        (
            "Post_Trump_Tariff (>=2025-04-01)",
            elig.loc[elig["Date"] >= pd.Timestamp(TRUMP_SHOCK_REF_START)],
        ),
    ]
    overall_regime_df = pd.DataFrame([_variance_decomp_row(s, lbl) for lbl, s in regime_specs])

    # 2. 年次別
    yearly_rows = [
        _variance_decomp_row(grp, str(yr))
        for yr, grp in elig.groupby("calendar_year", sort=True)
    ]
    yearly_df = pd.DataFrame(yearly_rows)

    # 3. 半期別
    halfyear_rows = [
        _variance_decomp_row(grp, str(hy))
        for hy, grp in elig.groupby("half_year", sort=True)
    ]
    halfyear_df = pd.DataFrame(halfyear_rows)

    # 4. レジーム間ボラティリティ変化検定
    test_pairs = [
        (
            "Pre_BOJ_All vs Post_BOJ_All",
            elig.loc[elig["Date"] <= pd.Timestamp(PRE_BOJ_END)],
            elig.loc[elig["Date"] >= pd.Timestamp(BOJ_SHOCK_REF_START)],
        ),
        (
            "Pre_BOJ_2Y vs Post_BOJ_All",
            elig.loc[
                (elig["Date"] >= pd.Timestamp(PRE_BOJ_2Y_START))
                & (elig["Date"] <= pd.Timestamp(PRE_BOJ_END))
            ],
            elig.loc[elig["Date"] >= pd.Timestamp(BOJ_SHOCK_REF_START)],
        ),
        (
            "Pre_BOJ_2Y vs Post_BOJ_Ex_Aug2024",
            elig.loc[
                (elig["Date"] >= pd.Timestamp(PRE_BOJ_2Y_START))
                & (elig["Date"] <= pd.Timestamp(PRE_BOJ_END))
            ],
            elig.loc[elig["Date"] >= pd.Timestamp(BOJ_SHOCK_EX_AUG_START)],
        ),
    ]
    test_rows = []
    ann_sqrt = math.sqrt(ANNUALIZATION_FACTOR)
    for pair_name, pre_df, post_df in test_pairs:
        for comp_name, col in [("CC", "log_ret_cc"), ("Overnight", "log_ret_on"), ("Intraday", "log_ret_id")]:
            x = pre_df[col].to_numpy(dtype=float)
            y = post_df[col].to_numpy(dtype=float)
            var_pre = float(np.var(x, ddof=1))
            var_post = float(np.var(y, ddof=1))
            f_stat = var_post / var_pre if var_pre > 0 else np.nan
            f_pval = _two_sided_f_pvalue(f_stat, len(y) - 1, len(x) - 1)
            lev_stat, lev_pval = _levene_test(x, y)
            test_rows.append(
                {
                    "comparison": pair_name,
                    "component": comp_name,
                    "n_pre": len(x),
                    "n_post": len(y),
                    "vol_pre_ann": math.sqrt(var_pre) * ann_sqrt,
                    "vol_post_ann": math.sqrt(var_post) * ann_sqrt,
                    "vol_ratio_post_to_pre": math.sqrt(f_stat) if np.isfinite(f_stat) else np.nan,
                    "var_ratio_post_to_pre": f_stat,
                    "f_test_pvalue": f_pval,
                    "levene_stat": lev_stat,
                    "levene_pvalue": lev_pval,
                }
            )
    regime_tests_df = pd.DataFrame(test_rows)

    return {
        "overall_and_regime": overall_regime_df,
        "yearly": yearly_df,
        "halfyear": halfyear_df,
        "regime_tests": regime_tests_df,
    }


def _reversal_summary_row(sub: pd.DataFrame, group_name: str, subset_name: str) -> dict[str, Any]:
    """指定条件における翌日リターンおよびリバーサル統計量を算出する."""
    n = len(sub)
    row: dict[str, Any] = {
        "group": group_name,
        "subset": subset_name,
        "n_obs": n,
    }
    if n == 0:
        return row

    row["mean_day_ret_cc"] = float(sub["log_ret_cc"].mean())
    row["mean_day_ret_on"] = float(sub["log_ret_on"].mean())
    row["mean_day_ret_id"] = float(sub["log_ret_id"].mean())
    row["mean_abs_day_ret_cc"] = float(np.abs(sub["log_ret_cc"]).mean())

    for suffix in ("cc", "on", "id"):
        nxt = sub[f"next_log_ret_{suffix}"].to_numpy(dtype=float)
        rev = sub[f"rev_ret_next_{suffix}"].dropna().to_numpy(dtype=float)
        rat = sub[f"rev_ratio_next_{suffix}"].dropna().to_numpy(dtype=float)

        row[f"mean_next_{suffix}"] = float(np.mean(nxt))
        row[f"median_next_{suffix}"] = float(np.median(nxt))

        if len(rev) >= 2:
            m_rev = float(np.mean(rev))
            sd_rev = float(np.std(rev, ddof=1))
            se_rev = sd_rev / math.sqrt(len(rev))
            t_val = m_rev / se_rev if se_rev > 0 else np.nan
            p_val = _two_sided_t_pvalue(t_val, len(rev) - 1)
        elif len(rev) == 1:
            m_rev, se_rev, t_val, p_val = float(rev[0]), np.nan, np.nan, np.nan
        else:
            m_rev, se_rev, t_val, p_val = np.nan, np.nan, np.nan, np.nan

        row[f"mean_rev_{suffix}"] = m_rev
        row[f"se_rev_{suffix}"] = se_rev
        row[f"t_stat_rev_{suffix}"] = t_val
        row[f"p_val_rev_{suffix}"] = p_val
        row[f"median_rev_{suffix}"] = float(np.median(rev)) if len(rev) > 0 else np.nan
        row[f"rev_hit_rate_{suffix}"] = float(np.mean(rev > 0)) if len(rev) > 0 else np.nan
        row[f"mean_rev_ratio_{suffix}"] = float(np.mean(rat)) if len(rat) > 0 else np.nan
        row[f"median_rev_ratio_{suffix}"] = float(np.median(rat)) if len(rat) > 0 else np.nan

    # 翌日リバーサルのうち夜間が占める割合（mean_rev_cc != 0 のとき参考値）
    m_cc = row.get("mean_rev_cc", np.nan)
    m_on = row.get("mean_rev_on", np.nan)
    m_id = row.get("mean_rev_id", np.nan)
    if np.isfinite(m_cc) and abs(m_cc) > 1e-8:
        row["rev_contrib_share_on"] = m_on / m_cc
        row["rev_contrib_share_id"] = m_id / m_cc
    else:
        row["rev_contrib_share_on"] = np.nan
        row["rev_contrib_share_id"] = np.nan

    return row


def compute_reversal_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """統計的閾値別・レジーム別・前日駆動別の翌日リバーサル分析テーブルを作成する."""
    elig = df.loc[df["is_eligible_next_day"]].copy()

    # 1. 閾値別（全体・急落・急騰）
    threshold_specs = [
        ("All_Days", "All", elig),
        ("Normal_Days (|r|<2%)", "Normal", elig.loc[~elig["flag_abs_ge_2pct"]]),
        ("Abs>=2%", "All", elig.loc[elig["flag_abs_ge_2pct"]]),
        ("Abs>=2%", "Drop (r<=-2%)", elig.loc[elig["flag_drop_le_m2pct"]]),
        ("Abs>=2%", "Rally (r>=+2%)", elig.loc[elig["flag_rally_ge_p2pct"]]),
        ("Abs>=3%", "All", elig.loc[elig["flag_abs_ge_3pct"]]),
        ("Abs>=3%", "Drop (r<=-3%)", elig.loc[elig["flag_drop_le_m3pct"]]),
        ("Abs>=3%", "Rally (r>=+3%)", elig.loc[elig["flag_rally_ge_p3pct"]]),
        ("RollingZ>=2.0", "All", elig.loc[elig["flag_z_ge_2_0"]]),
        ("RollingZ>=2.0", "Drop (z<=-2.0)", elig.loc[elig["flag_z_drop_le_m2_0"]]),
        ("RollingZ>=2.0", "Rally (z>=+2.0)", elig.loc[elig["flag_z_rally_ge_p2_0"]]),
        ("RollingZ>=2.5", "All", elig.loc[elig["flag_z_ge_2_5"]]),
        ("RollingZ>=2.5", "Drop (z<=-2.5)", elig.loc[elig["flag_z_drop_le_m2_5"]]),
        ("RollingZ>=2.5", "Rally (z>=+2.5)", elig.loc[elig["flag_z_rally_ge_p2_5"]]),
        ("Quantile_5%", "All", elig.loc[elig["flag_q05_tail"]]),
        ("Quantile_5%", "Drop (Bottom 5%)", elig.loc[elig["flag_q05_drop"]]),
        ("Quantile_5%", "Rally (Top 5%)", elig.loc[elig["flag_q05_rally"]]),
        ("Quantile_1%", "All", elig.loc[elig["flag_q01_tail"]]),
        ("Quantile_1%", "Drop (Bottom 1%)", elig.loc[elig["flag_q01_drop"]]),
        ("Quantile_1%", "Rally (Top 1%)", elig.loc[elig["flag_q01_rally"]]),
    ]
    by_threshold_df = pd.DataFrame(
        [_reversal_summary_row(s, grp, sub_lbl) for grp, sub_lbl, s in threshold_specs]
    )

    # 2. 日銀ショック前後（参考レジーム）別の大幅変動リバーサル比較
    regime_rev_rows = []
    for reg_name, reg_df in elig.groupby("regime_boj_ref", sort=False):
        for cond_name, cond_mask in [
            ("All_Days", pd.Series(True, index=reg_df.index)),
            ("Abs>=2%_All", reg_df["flag_abs_ge_2pct"]),
            ("Abs>=2%_Drop", reg_df["flag_drop_le_m2pct"]),
            ("Abs>=2%_Rally", reg_df["flag_rally_ge_p2pct"]),
            ("RollingZ>=2.0_All", reg_df["flag_z_ge_2_0"]),
            ("RollingZ>=2.0_Drop", reg_df["flag_z_drop_le_m2_0"]),
            ("RollingZ>=2.0_Rally", reg_df["flag_z_rally_ge_p2_0"]),
        ]:
            regime_rev_rows.append(
                _reversal_summary_row(reg_df.loc[cond_mask], str(reg_name), cond_name)
            )
    by_regime_df = pd.DataFrame(regime_rev_rows)

    # 3. 当日の大幅変動が「夜間駆動」か「日中駆動」かによる翌日リバーサルの差異
    prior_driver_rows = []
    for cond_label, cond_df in [
        ("Abs>=2%_All", elig.loc[elig["flag_abs_ge_2pct"]]),
        ("Abs>=2%_Drop", elig.loc[elig["flag_drop_le_m2pct"]]),
        ("Abs>=2%_Rally", elig.loc[elig["flag_rally_ge_p2pct"]]),
        ("RollingZ>=2.0_All", elig.loc[elig["flag_z_ge_2_0"]]),
        ("RollingZ>=2.0_Drop", elig.loc[elig["flag_z_drop_le_m2_0"]]),
        ("RollingZ>=2.0_Rally", elig.loc[elig["flag_z_rally_ge_p2_0"]]),
    ]:
        for drv in ("Overnight", "Intraday"):
            sub_drv = cond_df.loc[cond_df["dominant_driver_day"] == drv]
            prior_driver_rows.append(
                _reversal_summary_row(sub_drv, cond_label, f"PriorDay_{drv}_Driven")
            )
    by_prior_driver_df = pd.DataFrame(prior_driver_rows)

    return {
        "by_threshold": by_threshold_df,
        "by_regime": by_regime_df,
        "by_prior_driver": by_prior_driver_df,
    }


def _ols_hc3(y: np.ndarray, x_dict: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """定数項付き OLS 回帰を実行し，通常標準誤差および HC3 頑健標準誤差を算出する."""
    n = len(y)
    col_names = ["const"] + list(x_dict.keys())
    X = np.column_stack([np.ones(n)] + [x_dict[k] for k in x_dict])
    k = X.shape[1]
    df_resid = n - k
    if df_resid <= 0:
        return []

    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    y_hat = X @ beta
    resid = y - y_hat

    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # HC3 頑健共分散行列: (X'X)^-1 X' diag(e_i^2 / (1 - h_ii)^2) X (X'X)^-1
    hat_diag = np.sum((X @ xtx_inv) * X, axis=1)
    denom = np.clip(1.0 - hat_diag, 1e-6, None)
    weights = (resid**2) / (denom**2)
    meat = X.T @ (X * weights[:, None])
    cov_hc3 = xtx_inv @ meat @ xtx_inv
    se_hc3 = np.sqrt(np.clip(np.diag(cov_hc3), 0.0, None))

    out_rows = []
    for idx, name in enumerate(col_names):
        b = float(beta[idx])
        se = float(se_hc3[idx])
        t_stat = b / se if se > 0 else np.nan
        p_val = _two_sided_t_pvalue(t_stat, df_resid)
        out_rows.append(
            {
                "term": name,
                "coef": b,
                "se_hc3": se,
                "t_stat_hc3": t_stat,
                "p_val_hc3": p_val,
                "r2": r2,
                "n_obs": n,
            }
        )
    return out_rows


def compute_predictive_regressions(df: pd.DataFrame) -> pd.DataFrame:
    """翌日夜間・日中リターンを前日リターン（CC および ON/ID分解）に回帰する."""
    elig = df.loc[df["is_eligible_next_day"]].copy()

    sample_specs = [
        ("All_Sample", elig),
        ("Extreme_Abs>=2%", elig.loc[elig["flag_abs_ge_2pct"]]),
        ("Extreme_Z>=2.0", elig.loc[elig["flag_z_ge_2_0"]]),
        ("Pre_BOJ (<=2024-07-31)", elig.loc[elig["Date"] <= pd.Timestamp(PRE_BOJ_END)]),
        ("Post_BOJ (>=2024-08-01)", elig.loc[elig["Date"] >= pd.Timestamp(BOJ_SHOCK_REF_START)]),
    ]

    all_rows = []
    for sample_name, sub in sample_specs:
        if len(sub) < 10:
            continue
        for dep_name, dep_col in [
            ("next_log_ret_cc", "next_log_ret_cc"),
            ("next_log_ret_on", "next_log_ret_on"),
            ("next_log_ret_id", "next_log_ret_id"),
        ]:
            y = sub[dep_col].to_numpy(dtype=float)

            # Model A: 単回帰（前日 CC リターン）
            rows_a = _ols_hc3(y, {"prev_log_ret_cc": sub["log_ret_cc"].to_numpy(dtype=float)})
            for r in rows_a:
                all_rows.append(
                    {"sample": sample_name, "model": "ModelA_PrevCC", "dep_var": dep_name, **r}
                )

            # Model B: 重回帰（前日 ON + 前日 ID）
            rows_b = _ols_hc3(
                y,
                {
                    "prev_log_ret_on": sub["log_ret_on"].to_numpy(dtype=float),
                    "prev_log_ret_id": sub["log_ret_id"].to_numpy(dtype=float),
                },
            )
            for r in rows_b:
                all_rows.append(
                    {"sample": sample_name, "model": "ModelB_PrevON_PrevID", "dep_var": dep_name, **r}
                )

    return pd.DataFrame(all_rows)


def extract_case_studies_and_top_days(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """日銀ショック・トランプショックの日次推移および全期間上位大幅変動日を抽出する."""
    cols = [
        "Date",
        "OpenPrice",
        "HighPrice",
        "LowPrice",
        "ClosePrice",
        "simple_ret_cc",
        "simple_ret_on",
        "simple_ret_id",
        "log_ret_cc",
        "log_ret_on",
        "log_ret_id",
        "log_range_hl",
        "dominant_driver_day",
        "z_score_cc_60d",
        "next_eligible_date",
        "next_simple_ret_cc",
        "next_simple_ret_on",
        "next_simple_ret_id",
        "next_log_ret_cc",
        "next_log_ret_on",
        "next_log_ret_id",
        "rev_ret_next_cc",
        "rev_ret_next_on",
        "rev_ret_next_id",
        "rev_ratio_next_on",
        "rev_ratio_next_id",
    ]

    results: dict[str, pd.DataFrame] = {}
    for key, (start_s, end_s) in CASE_STUDY_WINDOWS.items():
        mask = (
            df["is_eligible_return"]
            & (df["Date"] >= pd.Timestamp(start_s))
            & (df["Date"] <= pd.Timestamp(end_s))
        )
        results[key] = df.loc[mask, cols].copy()

    # 全期間 急落 Top 15 / 急騰 Top 15
    elig_next = df.loc[df["is_eligible_next_day"], cols].copy()
    top_drops = elig_next.nsmallest(15, "log_ret_cc").copy()
    top_drops.insert(0, "rank_type", "Top15_Drop")
    top_drops.insert(1, "rank", range(1, len(top_drops) + 1))

    top_rallies = elig_next.nlargest(15, "log_ret_cc").copy()
    top_rallies.insert(0, "rank_type", "Top15_Rally")
    top_rallies.insert(1, "rank", range(1, len(top_rallies) + 1))

    results["top_extreme_days"] = pd.concat([top_drops, top_rallies], ignore_index=True)
    return results


def compute_overnight_cap_diagnostics(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """TOPIX始値の特別気配キャップ（約±2%）の分布検証および非キャップ日でのレジーム比較を行う."""
    elig = df.loc[df["is_eligible_return"]].copy()

    # 1. 夜間リターン分布および ±1.8%, ±2.0% 到達頻度
    dist_rows = []
    for label, sub in [
        ("All_Sample", elig),
        ("Pre_BOJ_All (<=2024-07-31)", elig.loc[elig["Date"] <= pd.Timestamp(PRE_BOJ_END)]),
        ("Post_BOJ_All (>=2024-08-01)", elig.loc[elig["Date"] >= pd.Timestamp(BOJ_SHOCK_REF_START)]),
    ]:
        s_on = sub["simple_ret_on"].to_numpy(dtype=float)
        s_id = sub["simple_ret_id"].to_numpy(dtype=float)
        n = len(sub)
        dist_rows.append(
            {
                "group": label,
                "n_obs": n,
                "min_simple_on": float(np.min(s_on)),
                "q01_simple_on": float(np.quantile(s_on, 0.01)),
                "q99_simple_on": float(np.quantile(s_on, 0.99)),
                "max_simple_on": float(np.max(s_on)),
                "min_simple_id": float(np.min(s_id)),
                "max_simple_id": float(np.max(s_id)),
                "count_abs_on_ge_1_5pct": int(np.sum(np.abs(s_on) >= 0.015)),
                "pct_abs_on_ge_1_5pct": float(np.mean(np.abs(s_on) >= 0.015)),
                "count_abs_on_ge_1_8pct": int(np.sum(np.abs(s_on) >= 0.018)),
                "pct_abs_on_ge_1_8pct": float(np.mean(np.abs(s_on) >= 0.018)),
                "count_abs_on_ge_2_0pct": int(np.sum(np.abs(s_on) >= 0.020)),
                "pct_abs_on_ge_2_0pct": float(np.mean(np.abs(s_on) >= 0.020)),
                "count_abs_on_ge_2_5pct": int(np.sum(np.abs(s_on) >= 0.025)),
            }
        )
    cap_dist_df = pd.DataFrame(dist_rows)

    # 2. 非キャップ日（特別気配の壁に抵触しない日）に限定したレジーム比較
    noncap_specs = [
        (
            "AllDays_Pre_BOJ_All",
            elig.loc[elig["Date"] <= pd.Timestamp(PRE_BOJ_END)],
        ),
        (
            "AllDays_Post_BOJ_All",
            elig.loc[elig["Date"] >= pd.Timestamp(BOJ_SHOCK_REF_START)],
        ),
        (
            "NonCap(|r_on|<1.5%)_Pre_BOJ_All",
            elig.loc[
                (elig["Date"] <= pd.Timestamp(PRE_BOJ_END))
                & (np.abs(elig["simple_ret_on"]) < 0.015)
            ],
        ),
        (
            "NonCap(|r_on|<1.5%)_Pre_BOJ_2Y",
            elig.loc[
                (elig["Date"] >= pd.Timestamp(PRE_BOJ_2Y_START))
                & (elig["Date"] <= pd.Timestamp(PRE_BOJ_END))
                & (np.abs(elig["simple_ret_on"]) < 0.015)
            ],
        ),
        (
            "NonCap(|r_on|<1.5%)_Post_BOJ_All",
            elig.loc[
                (elig["Date"] >= pd.Timestamp(BOJ_SHOCK_REF_START))
                & (np.abs(elig["simple_ret_on"]) < 0.015)
            ],
        ),
        (
            "NonCap(|r_on|<1.5%)_Post_BOJ_Ex_Aug2024",
            elig.loc[
                (elig["Date"] >= pd.Timestamp(BOJ_SHOCK_EX_AUG_START))
                & (np.abs(elig["simple_ret_on"]) < 0.015)
            ],
        ),
        (
            "Normal(|r_cc|<2% & |r_on|<1.5%)_Pre_BOJ_2Y",
            elig.loc[
                (elig["Date"] >= pd.Timestamp(PRE_BOJ_2Y_START))
                & (elig["Date"] <= pd.Timestamp(PRE_BOJ_END))
                & (np.abs(elig["simple_ret_on"]) < 0.015)
                & (np.abs(elig["log_ret_cc"]) < 0.02)
            ],
        ),
        (
            "Normal(|r_cc|<2% & |r_on|<1.5%)_Post_BOJ_All",
            elig.loc[
                (elig["Date"] >= pd.Timestamp(BOJ_SHOCK_REF_START))
                & (np.abs(elig["simple_ret_on"]) < 0.015)
                & (np.abs(elig["log_ret_cc"]) < 0.02)
            ],
        ),
    ]
    noncap_regime_df = pd.DataFrame([_variance_decomp_row(s, lbl) for lbl, s in noncap_specs])

    return {
        "cap_distribution": cap_dist_df,
        "noncapped_regime": noncap_regime_df,
    }

