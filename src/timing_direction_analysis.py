"""TOPIX 頻度間ボラティリティ乖離のタイミング効果（大幅変動 vs 平時）および方向非対称性（下落 vs 上昇）検証モジュール.

実行方法（プロジェクトルート直下からモジュール指定）:
    python -m src.timing_direction_analysis

入力:
    output/data/topix_openclose_audit.csv
出力:
    output/tables/19_timing_exclusion_and_winsor_vr.csv
    output/tables/20_vr_decomp_by_timing.csv
    output/tables/21_vr_decomp_by_direction.csv
    output/tables/22_vr_decomp_by_4buckets.csv
    output/tables/23_event_study_by_direction.csv
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any

try:
    _script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _script_dir = os.getcwd()
_project_root = os.path.abspath(os.path.join(_script_dir, ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import numpy as np
import pandas as pd

from src.config import (
    ANNUALIZATION_FACTOR,
    BOJ_SHOCK_EX_AUG_START,
    BOJ_SHOCK_REF_START,
    DATA_DIR,
    PRE_BOJ_2Y_START,
    PRE_BOJ_END,
    TABLES_DIR,
    ensure_output_dirs,
)
from src.frequency_analysis import _lo_mackinlay_vr_test, _nonoverlap_block_vols


def _regime_specs(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """期間表記を日付ベースに統一した分析対象レジームを返す."""
    return [
        ("2014/03〜2026/12 (全期間)", df),
        ("2014/03〜2024/07", df.loc[df["Date"] <= pd.Timestamp(PRE_BOJ_END)]),
        (
            "2022/08〜2024/07",
            df.loc[
                (df["Date"] >= pd.Timestamp(PRE_BOJ_2Y_START))
                & (df["Date"] <= pd.Timestamp(PRE_BOJ_END))
            ],
        ),
        ("2024/08〜2026/12", df.loc[df["Date"] >= pd.Timestamp(BOJ_SHOCK_REF_START)]),
        ("2024/09〜2026/12", df.loc[df["Date"] >= pd.Timestamp(BOJ_SHOCK_EX_AUG_START)]),
    ]


def _segmented_vr(segments: list[np.ndarray], q: int) -> dict[str, float]:
    """複数連続セグメント（ショック月除外時等）を跨がずにプールした分散比・年率ボラを算出する."""
    all_r = np.concatenate(segments)
    mu = float(np.mean(all_r))
    n_tot = len(all_r)
    var1 = float(np.sum((all_r - mu) ** 2) / (n_tot - 1))
    vol_1d = math.sqrt(var1 * ANNUALIZATION_FACTOR)

    if q == 1:
        return {"vol_ann": vol_1d, "vr": 1.0, "n_pairs": n_tot}

    # 重複q日リターンを各セグメント内で独立に集計（欠落月の境界を跨がない）
    q_sq_sum = 0.0
    q_count = 0
    for seg in segments:
        if len(seg) < q:
            continue
        csum = np.concatenate([[0.0], np.cumsum(seg)])
        rq = csum[q:] - csum[:-q]
        q_sq_sum += float(np.sum((rq - q * mu) ** 2))
        q_count += len(rq)

    if q_count < 2 or var1 <= 0:
        return {"vol_ann": np.nan, "vr": np.nan, "n_pairs": q_count}

    # セグメント数に応じた自由度近似（平均q_countベース）
    var_q_per_day = q_sq_sum / (q * max(q_count - 1, 1))
    vr = var_q_per_day / var1
    vol_q_ann = math.sqrt(var_q_per_day * ANNUALIZATION_FACTOR)
    return {"vol_ann": vol_q_ann, "vr": vr, "n_pairs": q_count}


def compute_timing_exclusion_and_winsor(elig: pd.DataFrame) -> pd.DataFrame:
    """切り口②-A: ショック月除外およびウィンソライズによる頻度別ボラ・VR(k)の変化を検証する."""
    post = elig.loc[elig["Date"] >= pd.Timestamp(BOJ_SHOCK_REF_START)].copy()
    pre = elig.loc[elig["Date"] <= pd.Timestamp(PRE_BOJ_END)].copy()

    # 連続セグメント抽出（2024/08および2025/04を除外した平時区間）
    seg_2409_2503 = post.loc[
        (post["Date"] >= pd.Timestamp("2024-09-01"))
        & (post["Date"] <= pd.Timestamp("2025-03-31")),
        "log_ret_cc",
    ].to_numpy(dtype=float)
    seg_2505_2612 = post.loc[
        post["Date"] >= pd.Timestamp("2025-05-01"),
        "log_ret_cc",
    ].to_numpy(dtype=float)

    # 2024/08〜2026/12 のウィンソライズ系列（±3%, ±2%でクリップ）
    r_post = post["log_ret_cc"].to_numpy(dtype=float)
    r_post_win3 = np.clip(r_post, -0.03, 0.03)
    r_post_win2 = np.clip(r_post, -0.02, 0.02)
    r_post_ex_aug = post.loc[post["Date"] >= pd.Timestamp("2024-09-01"), "log_ret_cc"].to_numpy(dtype=float)
    r_pre = pre["log_ret_cc"].to_numpy(dtype=float)

    rows = []
    # 単一連続系列の評価
    single_cases = [
        ("2014/03〜2024/07 (全営業日)", r_pre),
        ("2024/08〜2026/12 (全営業日)", r_post),
        ("2024/09〜2026/12 (2024/08除外)", r_post_ex_aug),
        ("2024/08〜2026/12 (±3%ウィンソライズ)", r_post_win3),
        ("2024/08〜2026/12 (±2%ウィンソライズ)", r_post_win2),
    ]
    for label, arr in single_cases:
        lm1 = _lo_mackinlay_vr_test(arr, 1)
        lm5 = _lo_mackinlay_vr_test(arr, 5)
        lm21 = _lo_mackinlay_vr_test(arr, 21)
        nov5, _, _, _ = _nonoverlap_block_vols(arr, 5)
        nov21, _, _, _ = _nonoverlap_block_vols(arr, 21)
        rows.append(
            {
                "case": label,
                "n_obs": len(arr),
                "vol_1d_ann": lm1["vol_overlap_ann"],
                "vol_5d_overlap_ann": lm5["vol_overlap_ann"],
                "vol_5d_nonov_ann": nov5,
                "vol_21d_overlap_ann": lm21["vol_overlap_ann"],
                "vol_21d_nonov_ann": nov21,
                "vr_5d": lm5["vr"],
                "vr_21d": lm21["vr"],
                "z_het_5d": lm5["z_heterosk"],
                "p_het_5d": lm5["p_heterosk"],
                "z_het_21d": lm21["z_heterosk"],
                "p_het_21d": lm21["p_heterosk"],
                "ratio_21d_to_1d": lm21["vol_overlap_ann"] / lm1["vol_overlap_ann"],
            }
        )

    # 2024/08および2025/04の2大ショック月を除外した平時セグメント（境界跨ぎなし）
    s1 = _segmented_vr([seg_2409_2503, seg_2505_2612], 1)
    s5 = _segmented_vr([seg_2409_2503, seg_2505_2612], 5)
    s21 = _segmented_vr([seg_2409_2503, seg_2505_2612], 21)
    rows.append(
        {
            "case": "2024/08〜2026/12 (24/08・25/04両ショック月除外)",
            "n_obs": len(seg_2409_2503) + len(seg_2505_2612),
            "vol_1d_ann": s1["vol_ann"],
            "vol_5d_overlap_ann": s5["vol_ann"],
            "vol_5d_nonov_ann": np.nan,
            "vol_21d_overlap_ann": s21["vol_ann"],
            "vol_21d_nonov_ann": np.nan,
            "vr_5d": s5["vr"],
            "vr_21d": s21["vr"],
            "z_het_5d": np.nan,
            "p_het_5d": np.nan,
            "z_het_21d": np.nan,
            "p_het_21d": np.nan,
            "ratio_21d_to_1d": s21["vol_ann"] / s1["vol_ann"],
        }
    )

    # 2025/05〜2026/12 の単独連続区間（両ショック通過後の最新平時〜2026年）
    lm1_p = _lo_mackinlay_vr_test(seg_2505_2612, 1)
    lm5_p = _lo_mackinlay_vr_test(seg_2505_2612, 5)
    lm21_p = _lo_mackinlay_vr_test(seg_2505_2612, 21)
    nov5_p, _, _, _ = _nonoverlap_block_vols(seg_2505_2612, 5)
    nov21_p, _, _, _ = _nonoverlap_block_vols(seg_2505_2612, 21)
    rows.append(
        {
            "case": "2025/05〜2026/12 (両ショック後)",
            "n_obs": len(seg_2505_2612),
            "vol_1d_ann": lm1_p["vol_overlap_ann"],
            "vol_5d_overlap_ann": lm5_p["vol_overlap_ann"],
            "vol_5d_nonov_ann": nov5_p,
            "vol_21d_overlap_ann": lm21_p["vol_overlap_ann"],
            "vol_21d_nonov_ann": nov21_p,
            "vr_5d": lm5_p["vr"],
            "vr_21d": lm21_p["vr"],
            "z_het_5d": lm5_p["z_heterosk"],
            "p_het_5d": lm5_p["p_heterosk"],
            "z_het_21d": lm21_p["z_heterosk"],
            "p_het_21d": lm21_p["p_heterosk"],
            "ratio_21d_to_1d": lm21_p["vol_overlap_ann"] / lm1_p["vol_overlap_ann"],
        }
    )

    return pd.DataFrame(rows)


def _decompose_vr_by_masks(
    r: np.ndarray, mask_dict: dict[str, np.ndarray], horizons: tuple[int, ...] = (2, 5, 10, 21)
) -> list[dict[str, Any]]:
    """VR(k)-1 を起点日 t-m の排他的・網羅的マスク群に厳密加法分解する.

    数式:
        VR(k) - 1 = (2 / Var(r)) * sum_{m=1}^{k-1} (1 - m/k) * Cov(r_t, r_{t-m})
        Cov(r_t, r_{t-m}) = sum_{b} [ (1 / (N-m-1)) * sum_{t=m}^{N-1} (r_t - mu)(r_{t-m} - mu) * I(t-m in b) ]
    """
    n = len(r)
    mu = float(np.mean(r))
    dev = r - mu
    var_r = float(np.sum(dev**2) / (n - 1))

    out_rows = []
    for k in horizons:
        tot = 0.0
        bucket_contribs = {b: 0.0 for b in mask_dict}
        for m in range(1, k):
            if n <= m + 1:
                continue
            w = 2.0 * (1.0 - m / k) / (var_r * (n - m - 1))
            prod = dev[m:] * dev[:-m]
            tot += w * float(np.sum(prod))
            for b_name, b_mask in mask_dict.items():
                # 起点は t-m なので [:-m] のマスクを使用
                bucket_contribs[b_name] += w * float(np.sum(prod[b_mask[:-m]]))

        sum_buckets = sum(bucket_contribs.values())
        row: dict[str, Any] = {
            "horizon_k": k,
            "n_obs": n,
            "vr_minus_1_total": tot,
            "vr_implied": 1.0 + tot,
            "identity_diff": tot - sum_buckets,
        }
        for b_name, val in bucket_contribs.items():
            row[f"contrib_{b_name}"] = val
            row[f"share_{b_name}"] = val / tot if abs(tot) > 1e-8 else np.nan
            row[f"days_{b_name}"] = int(np.sum(mask_dict[b_name]))
            row[f"pct_days_{b_name}"] = float(np.mean(mask_dict[b_name]))
        out_rows.append(row)
    return out_rows


def compute_vr_decompositions(elig: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """切り口②・③および4象限クロスによる VR(k)-1 の厳密寄与分解を算出する."""
    timing_rows = []
    direction_rows = []
    bucket4_rows = []

    for reg_lbl, sub in _regime_specs(elig):
        r = sub["log_ret_cc"].to_numpy(dtype=float)
        dates = sub["Date"]

        # 1. タイミング分解（|r|>=2% vs |r|<2%，およびショック月24/08・25/04 vs それ以外）
        m_ext2 = np.abs(r) >= 0.02
        t_rows = _decompose_vr_by_masks(r, {"extreme_ge_2pct": m_ext2, "normal_lt_2pct": ~m_ext2})
        for row in t_rows:
            timing_rows.append({"regime": reg_lbl, "split_type": "Abs2pct_vs_Normal", **row})

        m_ext3 = np.abs(r) >= 0.03
        t_rows3 = _decompose_vr_by_masks(r, {"extreme_ge_3pct": m_ext3, "normal_lt_3pct": ~m_ext3})
        for row in t_rows3:
            timing_rows.append({"regime": reg_lbl, "split_type": "Abs3pct_vs_Normal", **row})

        m_shock_mo = (
            ((dates >= pd.Timestamp("2024-08-01")) & (dates <= pd.Timestamp("2024-08-31")))
            | ((dates >= pd.Timestamp("2025-04-01")) & (dates <= pd.Timestamp("2025-04-30")))
        ).to_numpy()
        t_rows_mo = _decompose_vr_by_masks(r, {"shock_months_2408_2504": m_shock_mo, "other_months": ~m_shock_mo})
        for row in t_rows_mo:
            timing_rows.append({"regime": reg_lbl, "split_type": "ShockMonths_vs_Other", **row})

        # 2. 方向分解（下落起点 r < 0 vs 上昇起点 r >= 0，および中心化ベース r < mu vs r >= mu）
        m_neg = r < 0.0
        d_rows = _decompose_vr_by_masks(r, {"down_day": m_neg, "up_day": ~m_neg})
        for row in d_rows:
            direction_rows.append({"regime": reg_lbl, "split_type": "ZeroThreshold", **row})

        # 3. 4区分クロス分解（急落 r<=-2%, 通常下落 -2%<r<0, 通常上昇 0<=r<+2%, 急騰 r>=+2%）
        b4_masks = {
            "drop_le_m2pct": r <= -0.02,
            "mild_down": (r > -0.02) & (r < 0.0),
            "mild_up": (r >= 0.0) & (r < 0.02),
            "rally_ge_p2pct": r >= 0.02,
        }
        b4_rows = _decompose_vr_by_masks(r, b4_masks)
        for row in b4_rows:
            bucket4_rows.append({"regime": reg_lbl, **row})

    return {
        "timing": pd.DataFrame(timing_rows),
        "direction": pd.DataFrame(direction_rows),
        "buckets4": pd.DataFrame(bucket4_rows),
    }


def compute_direction_event_study(elig: pd.DataFrame) -> pd.DataFrame:
    """切り口③-B: 下落日・急落日 vs 上昇日・急騰日のその後 h=1..21 営業日の累積平均回帰推移."""
    horizons = [1, 2, 3, 5, 10, 21]
    rows = []

    for reg_lbl, sub in _regime_specs(elig):
        r = sub["log_ret_cc"].to_numpy(dtype=float)
        n = len(r)
        mu = float(np.mean(r))
        r_dm = r - mu  # ドリフト控除後（純粋な平均回帰測定用）

        conds = [
            ("All_Down (r<0)", r < 0.0, -1.0),
            ("All_Up (r>0)", r > 0.0, 1.0),
            ("Drop (r<=-2%)", r <= -0.02, -1.0),
            ("Rally (r>=+2%)", r >= 0.02, 1.0),
            ("Mild_Down (-2%<r<0)", (r > -0.02) & (r < 0.0), -1.0),
            ("Mild_Up (0<r<+2%)", (r > 0.0) & (r < 0.02), 1.0),
        ]

        for cond_lbl, mask, sign_val in conds:
            idx_all = np.where(mask)[0]
            for h in horizons:
                valid_idx = idx_all[idx_all + h < n]
                if len(valid_idx) < 2:
                    continue
                cum_raw = np.array([float(np.sum(r[i + 1 : i + 1 + h])) for i in valid_idx])
                cum_dm = np.array([float(np.sum(r_dm[i + 1 : i + 1 + h])) for i in valid_idx])
                # 符号反転リバーサル（正＝逆張り平均回帰，負＝継続）
                rev_raw = -sign_val * cum_raw
                rev_dm = -sign_val * cum_dm
                day_r = r[valid_idx]
                retracement_dm = -cum_dm / day_r

                m_raw = float(np.mean(rev_raw))
                se_raw = float(np.std(rev_raw, ddof=1) / math.sqrt(len(rev_raw)))
                m_dm = float(np.mean(rev_dm))
                se_dm = float(np.std(rev_dm, ddof=1) / math.sqrt(len(rev_dm)))

                rows.append(
                    {
                        "regime": reg_lbl,
                        "condition": cond_lbl,
                        "horizon_h": h,
                        "n_events": len(valid_idx),
                        "mean_day_ret": float(np.mean(day_r)),
                        "mean_cum_raw": float(np.mean(cum_raw)),
                        "mean_rev_raw": m_raw,
                        "se_rev_raw": se_raw,
                        "t_stat_rev_raw": m_raw / se_raw if se_raw > 0 else np.nan,
                        "mean_rev_demeaned": m_dm,
                        "se_rev_demeaned": se_dm,
                        "t_stat_rev_demeaned": m_dm / se_dm if se_dm > 0 else np.nan,
                        "hit_rate_rev_raw": float(np.mean(rev_raw > 0)),
                        "hit_rate_rev_demeaned": float(np.mean(rev_dm > 0)),
                        "median_retracement_dm": float(np.median(retracement_dm)),
                    }
                )

    return pd.DataFrame(rows)


def _ols_hac(y: np.ndarray, X: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """OLS推定量およびNewey-West (Bartlettカーネル) HAC標準誤差を算出する."""
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    xu = X * resid[:, None]  # (n, k)

    # S_0
    S = xu.T @ xu
    L = min(max_lag, n - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma = xu[lag:].T @ xu[:-lag]
        S = S + w * (gamma + gamma.T)

    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return beta, se


def compute_reversion_rate_3axes(elig: pd.DataFrame) -> pd.DataFrame:
    """3つの切り口すべてで統一定義の「起点1%変動あたりのh日後累積戻し率(%)」を算出する.

    数理定義:
      超過累積収益率 Y_{t,h} = sum_{j=1}^h (r_{t+j} - mu)
      ① 時間帯: 同時重回帰 Y_{t,h} = a + b_ON * (r_ON,t - mu_ON) + b_ID * (r_ID,t - mu_ID) + e
               戻し率 = -b_ON * 100%, -b_ID * 100%  (Newey-West HAC, lag=h-1)
      ② タイミング / ③ 方向: 各区分 A に属する起点日 t に対して
               戻し率 = - [sum_{t in A} (r_t - mu) * Y_{t,h}] / [sum_{t in A} (r_t - mu)^2] * 100%
               （左図の VR(k)-1 寄与 = -分散シェア × 戻し率 と整合する条件付き傾き）
    """
    horizons = [1, 2, 3, 5, 10, 21]
    rows = []

    for reg_lbl, sub in _regime_specs(elig):
        r = sub["log_ret_cc"].to_numpy(dtype=float)
        r_on = sub["log_ret_on"].to_numpy(dtype=float)
        r_id = sub["log_ret_id"].to_numpy(dtype=float)
        n = len(r)
        mu = float(np.mean(r))
        mu_on = float(np.mean(r_on))
        mu_id = float(np.mean(r_id))
        dev = r - mu
        dev_on = r_on - mu_on
        dev_id = r_id - mu_id

        for h in horizons:
            m_len = n - h
            if m_len < 15:
                continue
            # 累積超過収益率 Y_{t, h} for t = 0 .. n-h-1
            csum = np.concatenate([[0.0], np.cumsum(dev)])
            Y = csum[1 + h :] - csum[1 : 1 + m_len]
            d0 = dev[:m_len]
            d_on0 = dev_on[:m_len]
            d_id0 = dev_id[:m_len]
            r0 = r[:m_len]

            # 軸①: 時間帯（同時重回帰）
            X_time = np.column_stack([np.ones(m_len), d_on0, d_id0])
            b_time, se_time = _ols_hac(Y, X_time, max_lag=max(h - 1, 0))
            for idx_b, grp_name in [(1, "Overnight (ON)"), (2, "Intraday (ID)")]:
                rev_rate = -float(b_time[idx_b])
                se_rate = float(se_time[idx_b])
                t_val = rev_rate / se_rate if se_rate > 0 else np.nan
                rows.append(
                    {
                        "regime": reg_lbl,
                        "axis": "1_TimeOfDay",
                        "group": grp_name,
                        "horizon_h": h,
                        "n_obs": m_len,
                        "reversion_rate": rev_rate,
                        "se_hac": se_rate,
                        "t_stat_hac": t_val,
                    }
                )

            # 軸②: タイミング（大幅変動 |r|>=2% vs 通常日 |r|<2%）
            # 軸③: 方向（下落 r<0 vs 上昇 r>=0，さらに参考で急落 r<=-2%・急騰 r>=+2%）
            cond_groups = [
                ("2_Timing", "Extreme (|r|>=2%)", np.abs(r0) >= 0.02),
                ("2_Timing", "Normal (|r|<2%)", np.abs(r0) < 0.02),
                ("3_Direction", "Down (r<0)", r0 < 0.0),
                ("3_Direction", "Up (r>=0)", r0 >= 0.0),
                ("3_Direction", "Drop (r<=-2%)", r0 <= -0.02),
                ("3_Direction", "Rally (r>=+2%)", r0 >= 0.02),
            ]
            for axis_name, grp_name, mask in cond_groups:
                n_g = int(np.sum(mask))
                if n_g < 5:
                    continue
                # 全体時系列上で非該当行を0とした説明変数 x_g = dev * I(mask) に対する定数項なし回帰
                # -> beta = sum(x_g * Y) / sum(x_g^2) となり，時系列順を維持したままHAC標準誤差が計算できる
                x_g = np.where(mask, d0, 0.0).reshape(-1, 1)
                b_g, se_g = _ols_hac(Y, x_g, max_lag=max(h - 1, 0))
                rev_rate = -float(b_g[0])
                se_rate = float(se_g[0])
                t_val = rev_rate / se_rate if se_rate > 0 else np.nan
                rows.append(
                    {
                        "regime": reg_lbl,
                        "axis": axis_name,
                        "group": grp_name,
                        "horizon_h": h,
                        "n_obs": n_g,
                        "reversion_rate": rev_rate,
                        "se_hac": se_rate,
                        "t_stat_hac": t_val,
                    }
                )

    return pd.DataFrame(rows)


def main() -> None:
    """タイミング効果・方向非対称性の追加集計を実行する."""
    ensure_output_dirs()
    audit_path = DATA_DIR / "topix_openclose_audit.csv"
    if not audit_path.exists():
        raise FileNotFoundError(f"監査パネルが見つかりません: {audit_path}")

    panel_df = pd.read_csv(audit_path, parse_dates=["Date"])
    elig = panel_df.loc[panel_df["is_eligible_return"]].copy()

    t_excl = compute_timing_exclusion_and_winsor(elig)
    decomps = compute_vr_decompositions(elig)
    ev_dir = compute_direction_event_study(elig)
    rev3 = compute_reversion_rate_3axes(elig)

    outputs = {
        "19_timing_exclusion_and_winsor_vr.csv": t_excl,
        "20_vr_decomp_by_timing.csv": decomps["timing"],
        "21_vr_decomp_by_direction.csv": decomps["direction"],
        "22_vr_decomp_by_4buckets.csv": decomps["buckets4"],
        "23_event_study_by_direction.csv": ev_dir,
        "24_reversion_rate_3axes.csv": rev3,
    }
    for fname, tbl in outputs.items():
        tbl.to_csv(TABLES_DIR / fname, index=False, encoding="utf-8-sig")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    print("=== [1] Timing Exclusion & Winsorized Volatility / VR ===")
    print(
        t_excl[
            ["case", "n_obs", "vol_1d_ann", "vol_5d_overlap_ann", "vol_21d_overlap_ann", "vr_5d", "vr_21d", "p_het_21d"]
        ].to_string(index=False)
    )

    print("\n=== [2] VR(k)-1 Decomposition by Timing (2024/08〜2026/12) ===")
    t_post = decomps["timing"]
    print(
        t_post[
            (t_post["regime"] == "2024/08〜2026/12") & (t_post["horizon_k"].isin([2, 5, 21]))
        ].to_string(index=False)
    )

    print("\n=== [3] VR(k)-1 Decomposition by Direction (Down vs Up) ===")
    d_tbl = decomps["direction"]
    print(
        d_tbl[
            d_tbl["regime"].isin(["2014/03〜2024/07", "2024/08〜2026/12", "2024/09〜2026/12"])
            & d_tbl["horizon_k"].isin([2, 5, 21])
        ][
            ["regime", "horizon_k", "vr_minus_1_total", "contrib_down_day", "contrib_up_day", "share_down_day", "share_up_day", "identity_diff"]
        ].to_string(index=False)
    )

    print("\n=== [4] VR(k)-1 4-Bucket Cross Decomposition (2024/08〜2026/12 & 2024/09〜2026/12) ===")
    b4 = decomps["buckets4"]
    print(
        b4[
            b4["regime"].isin(["2024/08〜2026/12", "2024/09〜2026/12"])
            & b4["horizon_k"].isin([2, 5, 21])
        ][
            ["regime", "horizon_k", "vr_minus_1_total", "contrib_drop_le_m2pct", "contrib_mild_down", "contrib_mild_up", "contrib_rally_ge_p2pct"]
        ].to_string(index=False)
    )

    print("\n=== [5] Direction Event Study (2024/08〜2026/12, h=1, 5, 21, Demeaned Reversal) ===")
    print(
        ev_dir[
            (ev_dir["regime"] == "2024/08〜2026/12") & (ev_dir["horizon_h"].isin([1, 5, 21]))
        ][
            ["condition", "horizon_h", "n_events", "mean_day_ret", "mean_rev_raw", "mean_rev_demeaned", "t_stat_rev_demeaned", "hit_rate_rev_demeaned"]
        ].to_string(index=False)
    )


    print("\n=== [6] Unified 3-Axis Reversion Rate per 1% Move (2024/08〜2026/12, h=1, 5, 21) ===")
    print(
        rev3[
            (rev3["regime"] == "2024/08〜2026/12") & (rev3["horizon_h"].isin([1, 5, 21]))
        ][
            ["axis", "group", "horizon_h", "n_obs", "reversion_rate", "se_hac", "t_stat_hac"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
