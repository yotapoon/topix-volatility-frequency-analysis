"""TOPIX 推定頻度（日次・週次・月次・マルチホライズン）別ボラティリティおよび分散比検証モジュール.

実行方法（プロジェクトルート直下からモジュール指定）:
    python -m src.frequency_analysis

入力:
    output/data/topix_openclose_audit.csv
出力:
    output/data/topix_weekly_audit.csv
    output/data/topix_monthly_audit.csv
    output/tables/15_freq_calendar_volatility.csv
    output/tables/16_freq_horizon_variance_ratio.csv
    output/tables/17_freq_autocorr_and_cross_decomp.csv
    output/tables/18_freq_yearly_daily_weekly_monthly.csv
    output/figures/fig08_frequency_vol_and_variance_ratio.png
    output/figures/fig09_freq_gap_decomp_and_rolling.png
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

# サブディレクトリ実行時のモジュール解決
try:
    _script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _script_dir = os.getcwd()
_project_root = os.path.abspath(os.path.join(_script_dir, ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None

from src.config import (
    ANNUALIZATION_FACTOR,
    BOJ_SHOCK_EX_AUG_START,
    BOJ_SHOCK_REF_START,
    DATA_DIR,
    FIGURES_DIR,
    KEY_EVENT_MARKERS,
    PRE_BOJ_2Y_START,
    PRE_BOJ_END,
    TABLES_DIR,
    TRUMP_SHOCK_REF_START,
    ensure_output_dirs,
)

HORIZONS = [1, 2, 3, 5, 10, 21, 42, 63]


def _configure_japanese_font() -> None:
    """利用可能な日本語フォントを自動設定する."""
    candidates = ["Yu Gothic", "Meiryo", "MS Gothic", "BIZ UDGothic", "IPAGothic", "Noto Sans CJK JP"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.dpi"] = 160
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25


def _two_sided_norm_pvalue(z_stat: float) -> float:
    """両側標準正規検定のp値を返す."""
    if not np.isfinite(z_stat):
        return np.nan
    return float(math.erfc(abs(z_stat) / math.sqrt(2.0)))


def _vol_ci95_chisq(vol_ann: float, n_obs: int) -> tuple[float, float]:
    """正規分布近似に基づく年率ボラティリティの95%信頼区間（カイ二乗分布）."""
    if not np.isfinite(vol_ann) or n_obs < 3 or scipy_stats is None:
        return np.nan, np.nan
    df = n_obs - 1
    lo = vol_ann * math.sqrt(df / float(scipy_stats.chi2.ppf(0.975, df)))
    hi = vol_ann * math.sqrt(df / float(scipy_stats.chi2.ppf(0.025, df)))
    return lo, hi


def _build_period_audit_table(
    elig_price: pd.DataFrame, period_col: str, end_flag_col: str
) -> pd.DataFrame:
    """週次（YearWeek）または月次（YearMonth）の監査可能な期間リターン表を構築する.

    Audibility First Policy に基づき，期間内の全レコードを保持し，
    期初・期末日，期間内営業日数，期間完結フラグ（is_complete_period），
    リターン算出適格フラグ（is_eligible_period_return）をすべて出力する．
    """
    rows = []
    for p_key, grp in elig_price.groupby(period_col, sort=True):
        grp = grp.sort_values("Date")
        last_row = grp.iloc[-1]
        is_complete = bool(last_row[end_flag_col])
        rows.append(
            {
                "period_key": int(p_key),
                "start_date": grp["Date"].iloc[0],
                "end_date": last_row["Date"],
                "n_bdays_in_period": int(len(grp)),
                "end_close": float(last_row["ClosePrice"]),
                "is_complete_period": is_complete,
                "sum_log_ret_on": float(grp["log_ret_on"].sum(min_count=1)),
                "sum_log_ret_id": float(grp["log_ret_id"].sum(min_count=1)),
                "sum_log_ret_cc": float(grp["log_ret_cc"].sum(min_count=1)),
            }
        )

    pdf = pd.DataFrame(rows).sort_values("end_date").reset_index(drop=True)
    pdf["prev_end_date"] = pdf["end_date"].shift(1)
    pdf["prev_end_close"] = pdf["end_close"].shift(1)
    pdf["log_ret_period"] = np.log(pdf["end_close"] / pdf["prev_end_close"])
    pdf["simple_ret_period"] = pdf["end_close"] / pdf["prev_end_close"] - 1.0
    pdf["identity_diff"] = pdf["log_ret_period"] - pdf["sum_log_ret_cc"]
    pdf["calendar_year"] = pdf["end_date"].dt.year
    pdf["is_eligible_period_return"] = pdf["log_ret_period"].notna() & pdf["is_complete_period"]
    pdf["exclusion_reason"] = np.where(
        pdf["is_eligible_period_return"],
        "OK",
        np.where(
            pdf["log_ret_period"].isna(),
            "FIRST_PERIOD_NO_PREV_CLOSE",
            "INCOMPLETE_TRAILING_PERIOD",
        ),
    )
    return pdf


def _regime_masks(dates: pd.Series) -> list[tuple[str, pd.Series]]:
    """分析対象の参考レジーム定義を返す."""
    return [
        ("All_Sample", pd.Series(True, index=dates.index)),
        ("Pre_BOJ_All (<=2024-07-31)", dates <= pd.Timestamp(PRE_BOJ_END)),
        (
            "Pre_BOJ_2Y (2022-08~2024-07)",
            (dates >= pd.Timestamp(PRE_BOJ_2Y_START)) & (dates <= pd.Timestamp(PRE_BOJ_END)),
        ),
        ("Post_BOJ_All (>=2024-08-01)", dates >= pd.Timestamp(BOJ_SHOCK_REF_START)),
        ("Post_BOJ_Ex_Aug2024 (>=2024-09-01)", dates >= pd.Timestamp(BOJ_SHOCK_EX_AUG_START)),
        ("Post_Trump_Tariff (>=2025-04-01)", dates >= pd.Timestamp(TRUMP_SHOCK_REF_START)),
    ]


def _lo_mackinlay_vr_test(r: np.ndarray, q: int) -> dict[str, Any]:
    """Lo & MacKinlay (1988) 分散比 VR(q) および不均一分散頑健 Z*(q) 統計量を算出する.

    重複（Overlapping）q日対数リターンを用い，自由度補正付き分散比を計算する．
    """
    n = len(r)
    if q == 1:
        var1 = float(np.var(r, ddof=1))
        return {
            "vr": 1.0,
            "vol_overlap_ann": math.sqrt(var1 * ANNUALIZATION_FACTOR),
            "z_homosk": 0.0,
            "p_homosk": 1.0,
            "z_heterosk": 0.0,
            "p_heterosk": 1.0,
        }

    if n <= 2 * q:
        return {
            "vr": np.nan,
            "vol_overlap_ann": np.nan,
            "z_homosk": np.nan,
            "p_homosk": np.nan,
            "z_heterosk": np.nan,
            "p_heterosk": np.nan,
        }

    mu = float(np.mean(r))
    # 1日分散（不偏）
    sigma2_a = float(np.sum((r - mu) ** 2) / (n - 1))

    # 重複 q日対数リターン
    csum = np.concatenate([[0.0], np.cumsum(r)])
    r_q = csum[q:] - csum[:-q]  # 長さ n - q + 1
    m = q * (n - q + 1) * (1.0 - q / n)
    sigma2_c = float(np.sum((r_q - q * mu) ** 2) / m)

    vr = sigma2_c / sigma2_a if sigma2_a > 0 else np.nan
    vol_overlap_ann = math.sqrt(sigma2_c * ANNUALIZATION_FACTOR) if sigma2_c >= 0 else np.nan

    # 同分散仮定の漸近分散 phi(q)
    phi_hom = (2.0 * (2.0 * q - 1.0) * (q - 1.0)) / (3.0 * q * n)
    z_hom = (vr - 1.0) / math.sqrt(phi_hom) if phi_hom > 0 else np.nan

    # 不均一分散頑健の漸近分散 phi*(q) = sum_{j=1}^{q-1} [2(q-j)/q]^2 * delta_j
    # ここで delta_j = sum(e_t^2 * e_{t-j}^2) / [sum(e_t^2)]^2  (O(1/n); 同分散時 phi*(q) -> phi(q))
    dev2 = (r - mu) ** 2
    denom = float(np.sum(dev2)) ** 2
    phi_het = 0.0
    if denom > 0:
        for j in range(1, q):
            delta_j = float(np.sum(dev2[j:] * dev2[:-j])) / denom
            weight = (2.0 * (q - j) / q) ** 2
            phi_het += weight * delta_j
    z_het = (vr - 1.0) / math.sqrt(phi_het) if phi_het > 0 else np.nan

    return {
        "vr": vr,
        "vol_overlap_ann": vol_overlap_ann,
        "z_homosk": z_hom,
        "p_homosk": _two_sided_norm_pvalue(z_hom),
        "z_heterosk": z_het,
        "p_heterosk": _two_sided_norm_pvalue(z_het),
    }


def _nonoverlap_block_vols(r: np.ndarray, q: int) -> tuple[float, float, float, int]:
    """長さ q の非重複ブロックリターンを全開始オフセット (0..q-1) で算出し，平均・最小・最大年率ボラを返す."""
    n = len(r)
    if n < 2 * q:
        return np.nan, np.nan, np.nan, 0

    vols = []
    n_blocks_list = []
    for offset in range(q):
        sub = r[offset:]
        n_blocks = len(sub) // q
        if n_blocks < 3:
            continue
        blocks = sub[: n_blocks * q].reshape(n_blocks, q).sum(axis=1)
        vol_ann = float(np.std(blocks, ddof=1) * math.sqrt(ANNUALIZATION_FACTOR / q))
        vols.append(vol_ann)
        n_blocks_list.append(n_blocks)

    if not vols:
        return np.nan, np.nan, np.nan, 0
    return float(np.mean(vols)), float(np.min(vols)), float(np.max(vols)), int(min(n_blocks_list))


def compute_calendar_frequency_table(
    elig_ret: pd.DataFrame,
    weekly_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
) -> pd.DataFrame:
    """日次・週次（週末基準および曜日別）・月次（月末基準）の年率ボラティリティ比較表を作成する."""
    rows = []

    # 曜日別週次リターン計算用の補助関数（全営業日終値から各曜日の最終終値を取得）
    elig_ret_dow = elig_ret.copy()
    elig_ret_dow["dow"] = elig_ret_dow["Date"].dt.dayofweek  # 0=Mon .. 4=Fri

    for reg_name, d_mask in _regime_masks(elig_ret["Date"]):
        d_sub = elig_ret.loc[d_mask]
        d_start = d_sub["Date"].min()
        d_end = d_sub["Date"].max()

        # 1. 日次（年率化係数 252）
        r_d = d_sub["log_ret_cc"].to_numpy(dtype=float)
        n_d = len(r_d)
        vol_d = float(np.std(r_d, ddof=1) * math.sqrt(ANNUALIZATION_FACTOR))
        ci_d_lo, ci_d_hi = _vol_ci95_chisq(vol_d, n_d)

        # 2. 週次（MarketCalendar IsWeekEnd == 1，年率化係数 52，および実営業日数調整 252/avg_bdays）
        w_sub = weekly_df.loc[
            weekly_df["is_eligible_period_return"]
            & (weekly_df["end_date"] >= d_start)
            & (weekly_df["end_date"] <= d_end)
        ]
        r_w = w_sub["log_ret_period"].to_numpy(dtype=float)
        n_w = len(r_w)
        avg_bdays_w = float(w_sub["n_bdays_in_period"].mean()) if n_w > 0 else np.nan
        vol_w_52 = float(np.std(r_w, ddof=1) * math.sqrt(52.0)) if n_w >= 2 else np.nan
        vol_w_adj = (
            float(np.std(r_w, ddof=1) * math.sqrt(ANNUALIZATION_FACTOR / avg_bdays_w))
            if (n_w >= 2 and avg_bdays_w > 0)
            else np.nan
        )
        ci_w_lo, ci_w_hi = _vol_ci95_chisq(vol_w_52, n_w)

        # 曜日別週次（月〜金それぞれの終値→翌週同曜日終値）でサンプリング依存幅を確認
        dow_vols = []
        for dow_i in range(5):
            sub_dow = elig_ret_dow.loc[d_mask & (elig_ret_dow["dow"] == dow_i)]
            if len(sub_dow) >= 4:
                r_dow = np.diff(np.log(sub_dow["ClosePrice"].to_numpy(dtype=float)))
                # 祝日欠落で2週間空いた場合も実際の週数差で補正せず単純比較と併記（52週換算）
                dow_vols.append(float(np.std(r_dow, ddof=1) * math.sqrt(52.0)))
        vol_w_dow_min = float(np.min(dow_vols)) if dow_vols else np.nan
        vol_w_dow_max = float(np.max(dow_vols)) if dow_vols else np.nan
        vol_w_dow_mean = float(np.mean(dow_vols)) if dow_vols else np.nan

        # 3. 月次（MarketCalendar IsMonthEnd == 1，年率化係数 12，および実営業日数調整）
        m_sub = monthly_df.loc[
            monthly_df["is_eligible_period_return"]
            & (monthly_df["end_date"] >= d_start)
            & (monthly_df["end_date"] <= d_end)
        ]
        r_m = m_sub["log_ret_period"].to_numpy(dtype=float)
        n_m = len(r_m)
        avg_bdays_m = float(m_sub["n_bdays_in_period"].mean()) if n_m > 0 else np.nan
        vol_m_12 = float(np.std(r_m, ddof=1) * math.sqrt(12.0)) if n_m >= 2 else np.nan
        vol_m_adj = (
            float(np.std(r_m, ddof=1) * math.sqrt(ANNUALIZATION_FACTOR / avg_bdays_m))
            if (n_m >= 2 and avg_bdays_m > 0)
            else np.nan
        )
        ci_m_lo, ci_m_hi = _vol_ci95_chisq(vol_m_12, n_m)

        # 単純収益率ベース（参考：対数収益率との差異確認）
        vol_d_simple = float(np.std(d_sub["simple_ret_cc"].to_numpy(dtype=float), ddof=1) * math.sqrt(ANNUALIZATION_FACTOR))
        vol_w_simple = float(np.std(w_sub["simple_ret_period"].to_numpy(dtype=float), ddof=1) * math.sqrt(52.0)) if n_w >= 2 else np.nan
        vol_m_simple = float(np.std(m_sub["simple_ret_period"].to_numpy(dtype=float), ddof=1) * math.sqrt(12.0)) if n_m >= 2 else np.nan

        # 5営業日・21営業日非重複ブロック平均（開始日バイアスを消した週次・月次相当）
        vol_5d_nonov_mean, vol_5d_nonov_min, vol_5d_nonov_max, _ = _nonoverlap_block_vols(r_d, 5)
        vol_21d_nonov_mean, vol_21d_nonov_min, vol_21d_nonov_max, _ = _nonoverlap_block_vols(r_d, 21)

        rows.append(
            {
                "regime": reg_name,
                "date_start": str(d_start.date()),
                "date_end": str(d_end.date()),
                "n_daily": n_d,
                "n_weekly": n_w,
                "n_monthly": n_m,
                "vol_daily_ann": vol_d,
                "vol_daily_ci95_lo": ci_d_lo,
                "vol_daily_ci95_hi": ci_d_hi,
                "vol_weekly_52_ann": vol_w_52,
                "vol_weekly_bdayadj_ann": vol_w_adj,
                "vol_weekly_ci95_lo": ci_w_lo,
                "vol_weekly_ci95_hi": ci_w_hi,
                "vol_weekly_dow_mean": vol_w_dow_mean,
                "vol_weekly_dow_min": vol_w_dow_min,
                "vol_weekly_dow_max": vol_w_dow_max,
                "vol_5d_nonov_mean": vol_5d_nonov_mean,
                "vol_5d_nonov_min": vol_5d_nonov_min,
                "vol_5d_nonov_max": vol_5d_nonov_max,
                "vol_monthly_12_ann": vol_m_12,
                "vol_monthly_bdayadj_ann": vol_m_adj,
                "vol_monthly_ci95_lo": ci_m_lo,
                "vol_monthly_ci95_hi": ci_m_hi,
                "vol_21d_nonov_mean": vol_21d_nonov_mean,
                "vol_21d_nonov_min": vol_21d_nonov_min,
                "vol_21d_nonov_max": vol_21d_nonov_max,
                "ratio_weekly_to_daily": vol_w_52 / vol_d if vol_d > 0 else np.nan,
                "ratio_monthly_to_daily": vol_m_12 / vol_d if vol_d > 0 else np.nan,
                "ratio_5d_nonov_to_daily": vol_5d_nonov_mean / vol_d if vol_d > 0 else np.nan,
                "ratio_21d_nonov_to_daily": vol_21d_nonov_mean / vol_d if vol_d > 0 else np.nan,
                "vol_daily_simple_ann": vol_d_simple,
                "vol_weekly_simple_ann": vol_w_simple,
                "vol_monthly_simple_ann": vol_m_simple,
            }
        )

    return pd.DataFrame(rows)


def compute_horizon_variance_ratio_table(elig_ret: pd.DataFrame) -> pd.DataFrame:
    """マルチホライズン（k=1..63営業日）の重複／非重複年率ボラティリティと Lo-MacKinlay 分散比検定."""
    rows = []
    for reg_name, mask in _regime_masks(elig_ret["Date"]):
        sub = elig_ret.loc[mask]
        r_cc = sub["log_ret_cc"].to_numpy(dtype=float)
        r_on = sub["log_ret_on"].to_numpy(dtype=float)
        r_id = sub["log_ret_id"].to_numpy(dtype=float)

        for q in HORIZONS:
            lm_cc = _lo_mackinlay_vr_test(r_cc, q)
            lm_on = _lo_mackinlay_vr_test(r_on, q)
            lm_id = _lo_mackinlay_vr_test(r_id, q)
            nonov_mean, nonov_min, nonov_max, n_blocks = _nonoverlap_block_vols(r_cc, q)

            rows.append(
                {
                    "regime": reg_name,
                    "horizon_k_bdays": q,
                    "n_daily_obs": len(r_cc),
                    "n_nonov_blocks": n_blocks,
                    "vol_cc_overlap_ann": lm_cc["vol_overlap_ann"],
                    "vol_cc_nonov_mean_ann": nonov_mean,
                    "vol_cc_nonov_min_ann": nonov_min,
                    "vol_cc_nonov_max_ann": nonov_max,
                    "vr_cc": lm_cc["vr"],
                    "sqrt_vr_cc": math.sqrt(lm_cc["vr"]) if np.isfinite(lm_cc["vr"]) and lm_cc["vr"] >= 0 else np.nan,
                    "z_homosk_cc": lm_cc["z_homosk"],
                    "p_homosk_cc": lm_cc["p_homosk"],
                    "z_heterosk_cc": lm_cc["z_heterosk"],
                    "p_heterosk_cc": lm_cc["p_heterosk"],
                    "vol_on_overlap_ann": lm_on["vol_overlap_ann"],
                    "vr_on": lm_on["vr"],
                    "vol_id_overlap_ann": lm_id["vol_overlap_ann"],
                    "vr_id": lm_id["vr"],
                }
            )

    return pd.DataFrame(rows)


def compute_autocorr_and_cross_decomp(elig_ret: pd.DataFrame) -> pd.DataFrame:
    """日次リターンの自己相関および分散比逸脱 (VR(k)-1) の4成分共分散分解を算出する.

    VR(k) - 1 = (2 / Var(r_CC)) * sum_{m=1}^{k-1} (1 - m/k) * Cov(r_CC,t, r_CC,t-m)
    ここで Cov(r_CC,t, r_CC,t-m) は厳密に以下の4項に分解される:
      1. Cov(r_ON,t, r_ON,t-m)   [夜間→夜間 自己共分散]
      2. Cov(r_ID,t, r_ID,t-m)   [日中→日中 自己共分散]
      3. Cov(r_ON,t, r_ID,t-m)   [前日日中→翌日夜間 交差共分散]
      4. Cov(r_ID,t, r_ON,t-m)   [前日夜間→翌日日中 交差共分散]
    """
    rows = []
    for reg_name, mask in _regime_masks(elig_ret["Date"]):
        sub = elig_ret.loc[mask]
        r_cc = sub["log_ret_cc"].to_numpy(dtype=float)
        r_on = sub["log_ret_on"].to_numpy(dtype=float)
        r_id = sub["log_ret_id"].to_numpy(dtype=float)

        var_cc = float(np.var(r_cc, ddof=1))

        # ラグ別自己相関・4成分共分散（m = 1..20）
        lag_covs: dict[int, dict[str, float]] = {}
        for m in range(1, 21):
            if len(r_cc) <= m + 2:
                continue
            c_cc = float(np.cov(r_cc[m:], r_cc[:-m], ddof=1)[0, 1])
            c_on_on = float(np.cov(r_on[m:], r_on[:-m], ddof=1)[0, 1])
            c_id_id = float(np.cov(r_id[m:], r_id[:-m], ddof=1)[0, 1])
            c_id_to_on = float(np.cov(r_on[m:], r_id[:-m], ddof=1)[0, 1])  # lag m の ID -> 当日 ON
            c_on_to_id = float(np.cov(r_id[m:], r_on[:-m], ddof=1)[0, 1])  # lag m の ON -> 当日 ID
            lag_covs[m] = {
                "c_cc": c_cc,
                "c_on_on": c_on_on,
                "c_id_id": c_id_id,
                "c_id_to_on": c_id_to_on,
                "c_on_to_id": c_on_to_id,
            }

        for k in (2, 5, 10, 21):
            tot_cc = 0.0
            tot_on_on = 0.0
            tot_id_id = 0.0
            tot_id_to_on = 0.0
            tot_on_to_id = 0.0
            for m in range(1, k):
                if m not in lag_covs:
                    continue
                w = 2.0 * (1.0 - m / k) / var_cc
                tot_cc += w * lag_covs[m]["c_cc"]
                tot_on_on += w * lag_covs[m]["c_on_on"]
                tot_id_id += w * lag_covs[m]["c_id_id"]
                tot_id_to_on += w * lag_covs[m]["c_id_to_on"]
                tot_on_to_id += w * lag_covs[m]["c_on_to_id"]

            decomp_sum = tot_on_on + tot_id_id + tot_id_to_on + tot_on_to_id
            lag1_rho = lag_covs[1]["c_cc"] / var_cc if 1 in lag_covs else np.nan
            lag2_rho = lag_covs[2]["c_cc"] / var_cc if 2 in lag_covs else np.nan
            lag3_rho = lag_covs[3]["c_cc"] / var_cc if 3 in lag_covs else np.nan

            rows.append(
                {
                    "regime": reg_name,
                    "horizon_k": k,
                    "n_daily_obs": len(r_cc),
                    "acf_lag1_cc": lag1_rho,
                    "acf_lag2_cc": lag2_rho,
                    "acf_lag3_cc": lag3_rho,
                    "vr_minus_1_total": tot_cc,
                    "vr_implied": 1.0 + tot_cc,
                    "contrib_on_to_on": tot_on_on,
                    "contrib_id_to_id": tot_id_id,
                    "contrib_prevID_to_nextON": tot_id_to_on,
                    "contrib_prevON_to_nextID": tot_on_to_id,
                    "decomp_identity_diff": tot_cc - decomp_sum,
                }
            )

    return pd.DataFrame(rows)


def compute_yearly_frequency_table(
    elig_ret: pd.DataFrame, weekly_df: pd.DataFrame, monthly_df: pd.DataFrame
) -> pd.DataFrame:
    """年次別の日次・週次・月次年率ボラティリティ比較表を作成する."""
    rows = []
    for yr, d_grp in elig_ret.groupby("calendar_year", sort=True):
        r_d = d_grp["log_ret_cc"].to_numpy(dtype=float)
        vol_d = float(np.std(r_d, ddof=1) * math.sqrt(ANNUALIZATION_FACTOR))

        w_grp = weekly_df.loc[weekly_df["is_eligible_period_return"] & (weekly_df["calendar_year"] == yr)]
        vol_w = float(np.std(w_grp["log_ret_period"].to_numpy(dtype=float), ddof=1) * math.sqrt(52.0)) if len(w_grp) >= 2 else np.nan

        m_grp = monthly_df.loc[monthly_df["is_eligible_period_return"] & (monthly_df["calendar_year"] == yr)]
        vol_m = float(np.std(m_grp["log_ret_period"].to_numpy(dtype=float), ddof=1) * math.sqrt(12.0)) if len(m_grp) >= 2 else np.nan

        lm5 = _lo_mackinlay_vr_test(r_d, 5)
        lm21 = _lo_mackinlay_vr_test(r_d, 21)

        rows.append(
            {
                "year": int(yr),
                "n_daily": len(r_d),
                "n_weekly": len(w_grp),
                "n_monthly": len(m_grp),
                "vol_daily_ann": vol_d,
                "vol_weekly_52_ann": vol_w,
                "vol_monthly_12_ann": vol_m,
                "vol_5d_overlap_ann": lm5["vol_overlap_ann"],
                "vol_21d_overlap_ann": lm21["vol_overlap_ann"],
                "vr_5d": lm5["vr"],
                "vr_21d": lm21["vr"],
                "ratio_weekly_to_daily": vol_w / vol_d if (np.isfinite(vol_w) and vol_d > 0) else np.nan,
                "ratio_monthly_to_daily": vol_m / vol_d if (np.isfinite(vol_m) and vol_d > 0) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def plot_frequency_vol_and_vr(
    cal_df: pd.DataFrame, vr_df: pd.DataFrame, out_dir: Path = FIGURES_DIR
) -> Path:
    """レジーム別の頻度別年率ボラティリティ比較およびホライズン別分散比曲線."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left: レジーム別 日次 vs 週次 vs 月次 vs 21日非重複平均
    short_map = {
        "All_Sample": "全期間\n(14~26)",
        "Pre_BOJ_All (<=2024-07-31)": "日銀前\n(全期間)",
        "Pre_BOJ_2Y (2022-08~2024-07)": "日銀前\n(直前2年)",
        "Post_BOJ_All (>=2024-08-01)": "日銀後\n(24/08~)",
        "Post_BOJ_Ex_Aug2024 (>=2024-09-01)": "日銀後\n(24/08除)",
        "Post_Trump_Tariff (>=2025-04-01)": "トランプ後\n(25/04~)",
    }
    x = np.arange(len(cal_df))
    w = 0.20

    v_d = cal_df["vol_daily_ann"] * 100
    v_w = cal_df["vol_weekly_52_ann"] * 100
    v_m = cal_df["vol_monthly_12_ann"] * 100
    v_21 = cal_df["vol_21d_nonov_mean"] * 100

    ax1.bar(x - 1.5 * w, v_d, width=w, label="日次 (√252)", color="#1f2937")
    ax1.bar(x - 0.5 * w, v_w, width=w, label="週次・週末基準 (√52)", color="#2563eb")
    ax1.bar(x + 0.5 * w, v_m, width=w, label="月次・月末基準 (√12)", color="#dc2626")
    ax1.bar(x + 1.5 * w, v_21, width=w, label="21営業日非重複平均", color="#f59e0b")

    # 数値ラベル（日次・週次・月次）
    for i in range(len(cal_df)):
        ax1.text(x[i] - 1.5 * w, v_d.iloc[i] + 0.4, f"{v_d.iloc[i]:.1f}", ha="center", va="bottom", fontsize=7.2, color="#111827")
        ax1.text(x[i] - 0.5 * w, v_w.iloc[i] + 0.4, f"{v_w.iloc[i]:.1f}", ha="center", va="bottom", fontsize=7.2, color="#1d4ed8")
        ax1.text(x[i] + 0.5 * w, v_m.iloc[i] + 0.4, f"{v_m.iloc[i]:.1f}", ha="center", va="bottom", fontsize=7.2, color="#b91c1c")

    ax1.axhline(20.0, color="#6b7280", ls=":", lw=1.0, alpha=0.7)
    ax1.axhline(15.0, color="#6b7280", ls="--", lw=1.0, alpha=0.7)
    ax1.set_ylim(0, float(v_d.max()) * 1.24)
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_map.get(r, r) for r in cal_df["regime"]], fontsize=8.5)
    ax1.set_ylabel("年率ボラティリティ (%)")
    ax1.set_title("推定頻度別の年率ボラティリティ比較（日次 vs 週次 vs 月次）", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.2, frameon=True)

    # Right: マルチホライズン分散比 VR(k) 曲線（ランダムウォーク=1.0）
    styles = [
        ("Pre_BOJ_All (<=2024-07-31)", "日銀前 (全期間)", "#6b7280", "o", "-"),
        ("Pre_BOJ_2Y (2022-08~2024-07)", "日銀前 (直前2年)", "#2563eb", "s", "--"),
        ("Post_BOJ_All (>=2024-08-01)", "日銀後 (24/08~)", "#dc2626", "^", "-"),
        ("Post_BOJ_Ex_Aug2024 (>=2024-09-01)", "日銀後 (24/08除)", "#d97706", "D", "-."),
    ]
    for reg_key, lbl, col, mk, ls in styles:
        sub = vr_df.loc[vr_df["regime"] == reg_key].sort_values("horizon_k_bdays")
        ax2.plot(
            sub["horizon_k_bdays"],
            sub["vr_cc"],
            marker=mk,
            ms=5.5,
            color=col,
            ls=ls,
            lw=1.7,
            label=lbl,
        )

    ax2.axhline(1.0, color="#111827", ls="--", lw=1.0, label="ランダムウォーク基準 (VR=1.0)")
    ax2.set_xscale("log")
    ax2.set_xticks(HORIZONS)
    ax2.set_xticklabels([str(h) for h in HORIZONS])
    ax2.set_xlabel("集計ホライズン k（営業日数，対数軸：5=週次，21=月次相当）")
    ax2.set_ylabel("分散比 VR(k) = Var(r^(k)) / [k * Var(r^(1))]")
    ax2.set_title("マルチホライズン分散比 VR(k) の推移（<1: 逆張り減衰，>1: 順張り増幅）", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.2, frameon=True)

    plt.tight_layout()
    path = out_dir / "fig08_frequency_vol_and_variance_ratio.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_decomp_and_rolling_freq(
    elig_ret: pd.DataFrame, decomp_df: pd.DataFrame, out_dir: Path = FIGURES_DIR
) -> Path:
    """ローリング252日における頻度別ボラ推移と，VR(k)-1 の4成分共分散分解."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.2, 9.2), gridspec_kw={"height_ratios": [1.2, 1.0]})

    # Top: ローリング252営業日における 1日・5日（重複）・21日（重複）年率ボラ推移
    df = elig_ret.copy()
    r1 = df["log_ret_cc"]
    r5 = r1.rolling(5).sum()
    r21 = r1.rolling(21).sum()

    vol_1d_252 = r1.rolling(252).std(ddof=1) * math.sqrt(ANNUALIZATION_FACTOR) * 100
    vol_5d_252 = r5.rolling(252).std(ddof=1) * math.sqrt(ANNUALIZATION_FACTOR / 5.0) * 100
    vol_21d_252 = r21.rolling(252).std(ddof=1) * math.sqrt(ANNUALIZATION_FACTOR / 21.0) * 100

    ax1.plot(df["Date"], vol_1d_252, label="日次 (k=1)", color="#111827", lw=1.6)
    ax1.plot(df["Date"], vol_5d_252, label="週次相当 (k=5 重複)", color="#2563eb", lw=1.45)
    ax1.plot(df["Date"], vol_21d_252, label="月次相当 (k=21 重複)", color="#dc2626", lw=1.45)
    ax1.axhline(20.0, color="#6b7280", ls=":", lw=0.9)
    ax1.axhline(15.0, color="#6b7280", ls="--", lw=0.9)

    y_max = float(np.nanmax(vol_1d_252)) * 1.12
    ax1.set_ylim(5, y_max)
    marker_colors = ["#b91c1c", "#d97706"]
    y_pos = [y_max * 0.95, y_max * 0.84]
    for idx, (lbl, dt_str) in enumerate(KEY_EVENT_MARKERS.items()):
        dt = pd.Timestamp(dt_str)
        c = marker_colors[idx % len(marker_colors)]
        ax1.axvline(dt, color=c, ls=":", lw=1.3)
        ax1.text(dt, y_pos[idx % len(y_pos)], f" {lbl}", color=c, fontsize=8.5, va="top", bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.5})

    ax1.set_ylabel("年率ボラティリティ (%)")
    ax1.set_title("ローリング1年（252営業日）の推定頻度別ボラティリティ推移", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper left", ncol=3, frameon=True)
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Bottom: VR(k) - 1 の4成分共分散分解（k=5, 21; Pre_BOJ vs Post_BOJ vs Post_BOJ_Ex_Aug2024）
    picks = [
        ("Pre_BOJ_All (<=2024-07-31)", 5, "日銀前(全)\nk=5(週次)"),
        ("Post_BOJ_All (>=2024-08-01)", 5, "日銀後(全)\nk=5(週次)"),
        ("Post_BOJ_Ex_Aug2024 (>=2024-09-01)", 5, "日銀後(8月除)\nk=5(週次)"),
        ("Pre_BOJ_All (<=2024-07-31)", 21, "日銀前(全)\nk=21(月次)"),
        ("Post_BOJ_All (>=2024-08-01)", 21, "日銀後(全)\nk=21(月次)"),
        ("Post_BOJ_Ex_Aug2024 (>=2024-09-01)", 21, "日銀後(8月除)\nk=21(月次)"),
    ]
    rows_p = []
    labels_p = []
    for reg_k, hk, lbl in picks:
        m = decomp_df[(decomp_df["regime"] == reg_k) & (decomp_df["horizon_k"] == hk)]
        if not m.empty:
            rows_p.append(m.iloc[0])
            labels_p.append(lbl)
    sub_p = pd.DataFrame(rows_p)

    x2 = np.arange(len(sub_p))
    w = 0.18
    ax2.bar(x2 - 1.5 * w, sub_p["contrib_on_to_on"], width=w, label="ON→ON 自己共分散", color="#3b82f6")
    ax2.bar(x2 - 0.5 * w, sub_p["contrib_id_to_id"], width=w, label="ID→ID 自己共分散", color="#ef4444")
    ax2.bar(x2 + 0.5 * w, sub_p["contrib_prevID_to_nextON"], width=w, label="前日ID→翌日ON 交差(逆張り)", color="#10b981")
    ax2.bar(x2 + 1.5 * w, sub_p["contrib_prevON_to_nextID"], width=w, label="前日ON→翌日ID 交差(順張り)", color="#f59e0b")
    ax2.plot(x2, sub_p["vr_minus_1_total"], marker="o", ms=6, color="#111827", lw=1.6, label="合計 VR(k) - 1")
    ax2.axhline(0.0, color="#374151", lw=0.9)

    y_min_d = float(min(sub_p["vr_minus_1_total"].min(), sub_p["contrib_id_to_id"].min()))
    y_max_d = float(max(sub_p["vr_minus_1_total"].max(), sub_p["contrib_prevON_to_nextID"].max()))
    ax2.set_ylim(y_min_d - 0.12, max(y_max_d + 0.08, 0.14))
    for i, val in enumerate(sub_p["vr_minus_1_total"]):
        va = "bottom" if val >= 0 else "top"
        offset = 0.025 if val >= 0 else -0.025
        ax2.text(x2[i], val + offset, f"{val:+.2f}", ha="center", va=va, fontsize=8.5, fontweight="bold", color="#111827")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels_p, fontsize=8.8)
    ax2.set_ylabel("分散比の1からの乖離 VR(k) - 1")
    ax2.set_title("頻度間ボラティリティ差 [VR(k) - 1] の夜間／日中 異時点間共分散分解", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower left", ncol=3, fontsize=8.2, frameon=True)

    plt.tight_layout()
    path = out_dir / "fig09_freq_gap_decomp_and_rolling.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    """頻度別ボラティリティ・分散比検証を実行する."""
    ensure_output_dirs()
    _configure_japanese_font()

    audit_path = DATA_DIR / "topix_openclose_audit.csv"
    if not audit_path.exists():
        raise FileNotFoundError(f"先に src.run_all を実行してください: {audit_path}")

    panel_df = pd.read_csv(audit_path, parse_dates=["Date"])
    elig_price = panel_df.loc[panel_df["is_eligible_price"]].copy()
    elig_ret = panel_df.loc[panel_df["is_eligible_return"]].copy()

    # 1. 週次・月次監査パネル生成
    weekly_df = _build_period_audit_table(elig_price, "YearWeek", "IsWeekEnd")
    monthly_df = _build_period_audit_table(elig_price, "YearMonth", "IsMonthEnd")
    weekly_df.to_csv(DATA_DIR / "topix_weekly_audit.csv", index=False, encoding="utf-8-sig")
    monthly_df.to_csv(DATA_DIR / "topix_monthly_audit.csv", index=False, encoding="utf-8-sig")

    # 2. 統計テーブル生成
    cal_df = compute_calendar_frequency_table(elig_ret, weekly_df, monthly_df)
    vr_df = compute_horizon_variance_ratio_table(elig_ret)
    decomp_df = compute_autocorr_and_cross_decomp(elig_ret)
    yearly_freq_df = compute_yearly_frequency_table(elig_ret, weekly_df, monthly_df)

    outputs = {
        "15_freq_calendar_volatility.csv": cal_df,
        "16_freq_horizon_variance_ratio.csv": vr_df,
        "17_freq_autocorr_and_cross_decomp.csv": decomp_df,
        "18_freq_yearly_daily_weekly_monthly.csv": yearly_freq_df,
    }
    for fname, tbl in outputs.items():
        tbl.to_csv(TABLES_DIR / fname, index=False, encoding="utf-8-sig")

    # 3. グラフ生成
    fig8 = plot_frequency_vol_and_vr(cal_df, vr_df, FIGURES_DIR)
    fig9 = plot_decomp_and_rolling_freq(elig_ret, decomp_df, FIGURES_DIR)

    # 4. 標準出力サマリー
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    print("=== Period Audit Check ===")
    print(f"Weekly total={len(weekly_df)}, eligible={int(weekly_df['is_eligible_period_return'].sum())}, "
          f"excluded={weekly_df.loc[~weekly_df['is_eligible_period_return'], ['period_key', 'end_date', 'exclusion_reason']].to_dict('records')}")
    print(f"Monthly total={len(monthly_df)}, eligible={int(monthly_df['is_eligible_period_return'].sum())}, "
          f"excluded={monthly_df.loc[~monthly_df['is_eligible_period_return'], ['period_key', 'end_date', 'exclusion_reason']].to_dict('records')}")

    print("\n=== Calendar Frequency Annualized Volatility ===")
    cols_c = [
        "regime",
        "n_daily",
        "n_weekly",
        "n_monthly",
        "vol_daily_ann",
        "vol_weekly_52_ann",
        "vol_5d_nonov_mean",
        "vol_monthly_12_ann",
        "vol_21d_nonov_mean",
        "ratio_weekly_to_daily",
        "ratio_monthly_to_daily",
    ]
    print(cal_df[cols_c].to_string(index=False))

    print("\n=== Lo-MacKinlay Variance Ratio (Key Horizons k=5, 21) ===")
    cols_v = [
        "regime",
        "horizon_k_bdays",
        "vol_cc_overlap_ann",
        "vol_cc_nonov_mean_ann",
        "vr_cc",
        "sqrt_vr_cc",
        "z_heterosk_cc",
        "p_heterosk_cc",
        "vr_on",
        "vr_id",
    ]
    print(vr_df.loc[vr_df["horizon_k_bdays"].isin([1, 5, 21, 63]), cols_v].to_string(index=False))

    print("\n=== Variance Ratio (VR(k) - 1) 4-Component Decomposition ===")
    cols_d = [
        "regime",
        "horizon_k",
        "acf_lag1_cc",
        "vr_minus_1_total",
        "contrib_on_to_on",
        "contrib_id_to_id",
        "contrib_prevID_to_nextON",
        "contrib_prevON_to_nextID",
    ]
    print(decomp_df.loc[decomp_df["horizon_k"].isin([2, 5, 21]), cols_d].to_string(index=False))

    print(f"\nSaved figures: {fig8}, {fig9}")


if __name__ == "__main__":
    main()
