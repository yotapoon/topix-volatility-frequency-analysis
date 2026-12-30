"""Phase 1: 頻度間ボラティリティ乖離のラグ別・頻度階層別リバーサル発生点特定スクリプト.

目的:
  日次(k=1) → 週次相当(k=5) → 月次相当(k=20, 21) にかけて年率ボラティリティが低下する構造を，
  以下の2つの観点から数理的厳密性を保って分解・検証する（四半期および月次→翌月は対象外）.
  1. 日次ラグ別プロファイル (m = 1..20):
     VR(k) - 1 = 2 * sum_{m=1}^{k-1} (1 - m/k) * rho(m)
     に基づき，各ラグ m の自己相関 rho(m)（不均一分散頑健SE），PACF(m)，AR(20)偏回帰係数，
     および VR(5)-1, VR(21)-1 への個別寄与・ラグ帯別寄与を算出する.
  2. 週次ブロック間リバーサル (Stage 1: 日次→週次 vs Stage 2: 週次→4週/月次):
     VR_W(4) - 1 = 1.5*rho_W(1) + 1.0*rho_W(2) + 0.5*rho_W(3)
     に基づき，週次収益率のラグ1〜3自己相関（全5開始オフセット平均・カレンダー週次），
     隣接日(m=1)を除外した1日ギャップ付き週次相関，および週次ラグ1共分散の
     m=1（境界日）/ m=2-4（週内近接）/ m=5-9（真の週次帯）への厳密分解を算出する.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

# プロジェクトルートを動的に sys.path へ追加
try:
    _script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _script_dir = os.getcwd()
_project_root = os.path.abspath(os.path.join(_script_dir, ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ANNUALIZATION_FACTOR, DATA_DIR, FIGURES_DIR, TABLES_DIR, ensure_output_dirs


def _normal_two_sided_p(z: float) -> float:
    if not np.isfinite(z):
        return np.nan
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _lag_band_label(m: int) -> str:
    if m == 1:
        return "1_m=1 (翌日)"
    if 2 <= m <= 4:
        return "2_m=2-4 (週内)"
    if 5 <= m <= 10:
        return "3_m=5-10 (1-2週)"
    return "4_m=11-20 (2-4週)"


def _regime_series_specs(elig: pd.DataFrame) -> list[tuple[str, np.ndarray, pd.DataFrame]]:
    """分析対象レジームの連続日次リターン系列を返す."""
    d = elig["Date"]
    specs_df = [
        ("2014/03〜2024/07", elig.loc[d <= pd.Timestamp("2024-07-31")].copy()),
        ("2024/08〜2026/12", elig.loc[d >= pd.Timestamp("2024-08-01")].copy()),
        ("2024/09〜2026/12", elig.loc[d >= pd.Timestamp("2024-09-01")].copy()),
        ("2025/05〜2026/12", elig.loc[d >= pd.Timestamp("2025-05-01")].copy()),
    ]
    out: list[tuple[str, np.ndarray, pd.DataFrame]] = []
    for lbl, sub in specs_df:
        out.append((lbl, sub["log_ret_cc"].to_numpy(dtype=float), sub))

    # 参考：2024/08〜2026/12 を ±2% でウィンソライズ（外れ値の影響分離確認用）
    sub_post = elig.loc[d >= pd.Timestamp("2024-08-01")].copy()
    r_w2 = np.clip(sub_post["log_ret_cc"].to_numpy(dtype=float), -0.02, 0.02)
    sub_w2 = sub_post.copy()
    sub_w2["log_ret_cc"] = r_w2
    out.append(("2024/08〜2026/12 (±2%クリップ)", r_w2, sub_w2))
    return out


def _compute_acf_het(r: np.ndarray, max_lag: int = 20) -> list[dict]:
    """自己相関 rho(m)（標準定義：分母は全期間の偏差平方和）と不均一分散頑健SEを算出する.

    Note:
      VR(k) - 1 = 2 * sum_{m=1}^{k-1} (1 - m/k) * rho(m) と一致させるため，
      rho_pop(m) = [sum_{t=m}^{T-1} dev_t * dev_{t-m}] / [sum_{t=0}^{T-1} dev_t^2]
      （正定値性を保証する標準標本ACF）と，不偏版 rho_unbiased(m) = (T/(T-m)) * rho_pop(m) の
      両方を保持する.
    """
    n = len(r)
    dev = r - np.mean(r)
    ss0 = float(np.sum(dev * dev))
    rows = []
    for m in range(1, max_lag + 1):
        a = dev[m:]
        b = dev[:-m]
        cov_sum = float(np.sum(a * b))
        rho_std = cov_sum / ss0 if ss0 > 0 else np.nan
        rho_unb = (cov_sum / (n - m)) / (ss0 / n) if ss0 > 0 else np.nan

        # i.i.d. 標準誤差 1/sqrt(T) と Lo-MacKinlay 系の不均一分散頑健SE
        se_iid = 1.0 / math.sqrt(n)
        # Var(rho_hat(m)) under heteroskedasticity (white noise null):
        # delta_m = sum_{t=m}^{T-1} (dev_t^2 * dev_{t-m}^2) / (sum dev_t^2)^2
        var_het = float(np.sum((a * a) * (b * b))) / (ss0 * ss0) if ss0 > 0 else np.nan
        se_het = math.sqrt(max(var_het, 0.0)) if np.isfinite(var_het) else np.nan
        t_het = rho_std / se_het if (se_het and se_het > 0) else np.nan
        t_iid = rho_std / se_iid if se_iid > 0 else np.nan
        rows.append(
            {
                "lag_m": m,
                "n_obs": n,
                "n_pairs": n - m,
                "acf_rho": rho_std,
                "acf_rho_unbiased": rho_unb,
                "se_iid": se_iid,
                "t_stat_iid": t_iid,
                "p_val_iid": _normal_two_sided_p(t_iid),
                "se_het": se_het,
                "t_stat_het": t_het,
                "p_val_het": _normal_two_sided_p(t_het),
            }
        )
    return rows


def _compute_pacf_and_ar(r: np.ndarray, max_lag: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """OLSベースの偏自己相関 PACF(m) および AR(max_lag) 同時偏回帰係数（HC3頑健SE）を算出する."""
    n = len(r)
    pacf = np.full(max_lag, np.nan)
    for m in range(1, max_lag + 1):
        y = r[m:]
        cols = [np.ones(n - m)] + [r[m - j : n - j] for j in range(1, m + 1)]
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        pacf[m - 1] = float(beta[-1])

    # AR(max_lag) 同時推定（HC3不均一分散頑健SE）
    y_ar = r[max_lag:]
    cols_ar = [np.ones(n - max_lag)] + [r[max_lag - j : n - j] for j in range(1, max_lag + 1)]
    X_ar = np.column_stack(cols_ar)
    xtx_inv = np.linalg.pinv(X_ar.T @ X_ar)
    beta_ar = xtx_inv @ (X_ar.T @ y_ar)
    resid = y_ar - X_ar @ beta_ar
    h_diag = np.sum((X_ar @ xtx_inv) * X_ar, axis=1)
    scale = np.clip(1.0 - h_diag, 1e-6, None)
    u_hc3 = (resid / scale)[:, None] * X_ar
    cov_hc3 = xtx_inv @ (u_hc3.T @ u_hc3) @ xtx_inv
    se_hc3 = np.sqrt(np.clip(np.diag(cov_hc3), 0.0, None))
    t_hc3 = beta_ar / np.where(se_hc3 > 0, se_hc3, np.nan)
    return pacf, beta_ar[1:], se_hc3[1:], t_hc3[1:]


def _nonoverlap_vol_stats(r: np.ndarray, k: int) -> tuple[float, float, float]:
    """全 k 通りの開始オフセットに対する非重複 k 日収益率の年率ボラ（平均・最小・最大）を返す."""
    vols = []
    for offset in range(k):
        sub = r[offset:]
        m_blk = len(sub) // k
        if m_blk < 3:
            continue
        blk = sub[: m_blk * k].reshape(m_blk, k).sum(axis=1)
        vols.append(float(np.std(blk, ddof=1) * math.sqrt(ANNUALIZATION_FACTOR / k)))
    if not vols:
        return np.nan, np.nan, np.nan
    return float(np.mean(vols)), float(np.min(vols)), float(np.max(vols))


def compute_stage_vol_decay(elig: pd.DataFrame) -> pd.DataFrame:
    """分析1-B (前段): 日次(k=1) → 週次(k=5) → 4週(k=20)/月次(k=21) の段階的ボラ減衰を算出する."""
    rows = []
    for reg_lbl, r, _ in _regime_series_specs(elig):
        n = len(r)
        s1_var = float(np.var(r, ddof=1))
        vol_1d = math.sqrt(s1_var * ANNUALIZATION_FACTOR)

        def _ov_vol(k: int) -> float:
            rk = pd.Series(r).rolling(k).sum().dropna().to_numpy()
            return float(np.std(rk, ddof=1) * math.sqrt(ANNUALIZATION_FACTOR / k))

        vol_5d_ov = _ov_vol(5)
        vol_20d_ov = _ov_vol(20)
        vol_21d_ov = _ov_vol(21)

        vol_5d_no, vol_5d_no_min, vol_5d_no_max = _nonoverlap_vol_stats(r, 5)
        vol_20d_no, _, _ = _nonoverlap_vol_stats(r, 20)
        vol_21d_no, _, _ = _nonoverlap_vol_stats(r, 21)

        vr5_ov = (vol_5d_ov / vol_1d) ** 2
        vr20_ov = (vol_20d_ov / vol_1d) ** 2
        vr21_ov = (vol_21d_ov / vol_1d) ** 2

        stage1_vol_ratio = vol_5d_ov / vol_1d
        stage2_20_vol_ratio = vol_20d_ov / vol_5d_ov
        stage2_21_vol_ratio = vol_21d_ov / vol_5d_ov

        rows.append(
            {
                "regime": reg_lbl,
                "n_obs": n,
                "vol_1d_ann": vol_1d,
                "vol_5d_ov_ann": vol_5d_ov,
                "vol_20d_ov_ann": vol_20d_ov,
                "vol_21d_ov_ann": vol_21d_ov,
                "vol_5d_nonov_mean_ann": vol_5d_no,
                "vol_5d_nonov_min_ann": vol_5d_no_min,
                "vol_5d_nonov_max_ann": vol_5d_no_max,
                "vol_20d_nonov_mean_ann": vol_20d_no,
                "vol_21d_nonov_mean_ann": vol_21d_no,
                "diff_5d_minus_1d_pt": (vol_5d_ov - vol_1d) * 100.0,
                "diff_21d_minus_5d_pt": (vol_21d_ov - vol_5d_ov) * 100.0,
                "diff_21d_minus_1d_pt": (vol_21d_ov - vol_1d) * 100.0,
                "stage1_vol_ratio_5_over_1": stage1_vol_ratio,
                "stage2_vol_ratio_20_over_5": stage2_20_vol_ratio,
                "stage2_vol_ratio_21_over_5": stage2_21_vol_ratio,
                "total_vol_ratio_21_over_1": vol_21d_ov / vol_1d,
                "vr_5d_ov": vr5_ov,
                "vr_20d_ov": vr20_ov,
                "vr_21d_ov": vr21_ov,
                "vr_stage2_20_over_5": vr20_ov / vr5_ov,
                "vr_stage2_21_over_5": vr21_ov / vr5_ov,
                "product_check_diff": (stage1_vol_ratio * stage2_21_vol_ratio) - (vol_21d_ov / vol_1d),
            }
        )
    return pd.DataFrame(rows)


def compute_daily_lag_profile(elig: pd.DataFrame, max_lag: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """分析1-A: 日次ラグ m=1..20 の ACF/PACF/AR(20) と VR(5), VR(20), VR(21) への厳密寄与分解."""
    lag_rows = []
    band_rows = []

    for reg_lbl, r, _ in _regime_series_specs(elig):
        acf_list = _compute_acf_het(r, max_lag=max_lag)
        pacf, ar_beta, ar_se, ar_t = _compute_pacf_and_ar(r, max_lag=max_lag)

        # 重複標本VRとの境界差分を確認するため直接VRも算出
        s1_var = float(np.var(r, ddof=1))
        vr_ov_map = {}
        for k in (5, 20, 21):
            rk = pd.Series(r).rolling(k).sum().dropna().to_numpy()
            vr_ov_map[k] = float(np.var(rk, ddof=1)) / (k * s1_var)

        # Bartlett和による VR(k)-1
        rhos = np.array([row["acf_rho"] for row in acf_list], dtype=float)
        bartlett_tot = {}
        for k in (5, 20, 21):
            ms = np.arange(1, k)
            ws = 2.0 * (1.0 - ms / float(k))
            bartlett_tot[k] = float(np.sum(ws * rhos[: k - 1]))

        cum5 = 0.0
        cum20 = 0.0
        cum21 = 0.0
        reg_lag_records = []
        for idx, row in enumerate(acf_list):
            m = row["lag_m"]
            rho = row["acf_rho"]
            w5 = 2.0 * (1.0 - m / 5.0) if m < 5 else 0.0
            w20 = 2.0 * (1.0 - m / 20.0) if m < 20 else 0.0
            w21 = 2.0 * (1.0 - m / 21.0) if m < 21 else 0.0

            c5 = w5 * rho
            c20 = w20 * rho
            c21 = w21 * rho
            cum5 += c5
            cum20 += c20
            cum21 += c21

            rec = {
                "regime": reg_lbl,
                **row,
                "lag_band": _lag_band_label(m),
                "pacf": float(pacf[idx]),
                "ar20_beta": float(ar_beta[idx]),
                "ar20_se_hc3": float(ar_se[idx]),
                "ar20_t_hc3": float(ar_t[idx]),
                "weight_vr5": w5,
                "contrib_vr5": c5,
                "cum_contrib_vr5": cum5,
                "weight_vr20": w20,
                "contrib_vr20": c20,
                "cum_contrib_vr20": cum20,
                "weight_vr21": w21,
                "contrib_vr21": c21,
                "cum_contrib_vr21": cum21,
                "share_of_vr21_minus_1": c21 / bartlett_tot[21] if abs(bartlett_tot[21]) > 1e-8 else np.nan,
            }
            lag_rows.append(rec)
            reg_lag_records.append(rec)

        reg_df = pd.DataFrame(reg_lag_records)
        for band_lbl, grp in reg_df.groupby("lag_band", sort=True):
            c5_b = float(grp["contrib_vr5"].sum())
            c20_b = float(grp["contrib_vr20"].sum())
            c21_b = float(grp["contrib_vr21"].sum())
            band_rows.append(
                {
                    "regime": reg_lbl,
                    "lag_band": band_lbl,
                    "n_lags": len(grp),
                    "mean_acf_rho": float(grp["acf_rho"].mean()),
                    "sum_acf_rho": float(grp["acf_rho"].sum()),
                    "contrib_vr5": c5_b,
                    "share_vr5": c5_b / bartlett_tot[5] if abs(bartlett_tot[5]) > 1e-8 else np.nan,
                    "contrib_vr20": c20_b,
                    "share_vr20": c20_b / bartlett_tot[20] if abs(bartlett_tot[20]) > 1e-8 else np.nan,
                    "contrib_vr21": c21_b,
                    "share_vr21": c21_b / bartlett_tot[21] if abs(bartlett_tot[21]) > 1e-8 else np.nan,
                    "vr21_minus_1_bartlett": bartlett_tot[21],
                    "vr21_minus_1_overlap": vr_ov_map[21] - 1.0,
                    "boundary_diff_vr21": (vr_ov_map[21] - 1.0) - bartlett_tot[21],
                }
            )

    return pd.DataFrame(lag_rows), pd.DataFrame(band_rows)


def compute_weekly_block_reversal(elig: pd.DataFrame, weekly_cal_df: pd.DataFrame) -> pd.DataFrame:
    """分析1-B (後段): 週次ブロック間リバーサル (L=1, 2, 3週)，1日ギャップ付き週次相関，および m=1/2-4/5-9 分解."""
    rows = []

    # カレンダー週次テーブルからレジーム別の週次自己相関を算出するヘルパー
    cal_elig = weekly_cal_df.loc[weekly_cal_df["is_eligible_period_return"]].copy()
    cal_elig["end_date"] = pd.to_datetime(cal_elig["end_date"])

    def _cal_weekly_series(reg_lbl: str) -> np.ndarray | None:
        if reg_lbl == "2014/03〜2024/07":
            s = cal_elig.loc[cal_elig["end_date"] <= pd.Timestamp("2024-07-31"), "log_ret_period"]
        elif reg_lbl == "2024/08〜2026/12":
            s = cal_elig.loc[cal_elig["end_date"] >= pd.Timestamp("2024-08-01"), "log_ret_period"]
        elif reg_lbl == "2024/09〜2026/12":
            s = cal_elig.loc[cal_elig["end_date"] >= pd.Timestamp("2024-09-01"), "log_ret_period"]
        elif reg_lbl == "2025/05〜2026/12":
            s = cal_elig.loc[cal_elig["end_date"] >= pd.Timestamp("2025-05-01"), "log_ret_period"]
        else:
            return None
        return s.to_numpy(dtype=float)

    for reg_lbl, r, _ in _regime_series_specs(elig):
        n = len(r)
        # 1. 非重複5営業日ブロック（全5開始オフセット）の週次ラグ L=1, 2, 3 自己相関
        offset_rhos: dict[int, list[float]] = {1: [], 2: [], 3: []}
        offset_vrw4: list[float] = []
        offset_n_weeks: list[int] = []
        for off in range(5):
            sub = r[off:]
            m_blk = len(sub) // 5
            if m_blk < 10:
                continue
            w_ret = sub[: m_blk * 5].reshape(m_blk, 5).sum(axis=1)
            offset_n_weeks.append(m_blk)
            w_dev = w_ret - np.mean(w_ret)
            wss = float(np.sum(w_dev * w_dev))
            r_l = {}
            for L in (1, 2, 3):
                rho_L = float(np.sum(w_dev[L:] * w_dev[:-L]) / wss) if wss > 0 else np.nan
                offset_rhos[L].append(rho_L)
                r_l[L] = rho_L
            # 4週(=20日)ブロックの週次ベースVR_W(4)
            m4 = m_blk // 4
            if m4 >= 3:
                w4 = w_ret[: m4 * 4].reshape(m4, 4).sum(axis=1)
                vrw4_dir = float(np.var(w4, ddof=1) / (4.0 * np.var(w_ret, ddof=1)))
                offset_vrw4.append(vrw4_dir)

        # 2. 重複5営業日収益率 R^(5)_t に対する理論・標本相関（および1日ギャップ付き R^(5)_t vs R^(5)_{t-6}）
        r5 = pd.Series(r).rolling(5).sum().dropna().to_numpy(dtype=float)
        r5_dev = r5 - np.mean(r5)
        var_r5 = float(np.mean(r5_dev * r5_dev))

        def _ov_corr(step: int) -> tuple[float, float, float]:
            a = r5_dev[step:]
            b = r5_dev[:-step]
            corr = float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))
            # Newey-West HAC SE for sample covariance / correlation of overlapping 5-day blocks (lag=4)
            z = a * b - np.mean(a * b)
            m_z = len(z)
            s0 = float(np.sum(z * z))
            for lg in range(1, min(5, m_z - 1)):
                w_b = 1.0 - lg / 5.0
                s0 += 2.0 * w_b * float(np.sum(z[lg:] * z[:-lg]))
            se_cov = math.sqrt(max(s0, 0.0)) / m_z
            se_corr = se_cov / var_r5 if var_r5 > 0 else np.nan
            t_val = corr / se_corr if (se_corr and se_corr > 0) else np.nan
            return corr, se_corr, t_val

        # 日次自己共分散から週次ラグ1共分散 Cov(R^(5)_t, R^(5)_{t-5}) を厳密に3分解
        # Cov(R5_t, R5_{t-5}) = sum_{m=1}^9 (5 - |m-5|) * gamma(m)
        # Var(R5_t) = 5*gamma(0) + 2*sum_{m=1}^4 (5-m)*gamma(m)
        dev = r - np.mean(r)
        gamma = {0: float(np.mean(dev * dev))}
        for m in range(1, 20):
            gamma[m] = float(np.sum(dev[m:] * dev[:-m]) / n)

        var_r5_theo = 5.0 * gamma[0] + 2.0 * sum((5 - m) * gamma[m] for m in range(1, 5))
        cov_w1_m1 = 1.0 * gamma[1]
        cov_w1_m2_4 = sum((5 - abs(m - 5)) * gamma[m] for m in range(2, 5))
        cov_w1_m5_9 = sum((5 - abs(m - 5)) * gamma[m] for m in range(5, 10))
        cov_w1_tot = cov_w1_m1 + cov_w1_m2_4 + cov_w1_m5_9

        # 同様に L=2 (m=6..14), L=3 (m=11..19) の理論週次自己相関
        theo_rho_w = {}
        for L in (1, 2, 3):
            cov_L = sum((5 - abs(u)) * gamma[5 * L + u] for u in range(-4, 5))
            theo_rho_w[L] = cov_L / var_r5_theo if var_r5_theo > 0 else np.nan

        # カレンダー週次
        w_cal = _cal_weekly_series(reg_lbl)
        cal_rhos = {1: np.nan, 2: np.nan, 3: np.nan}
        cal_n = 0
        if w_cal is not None and len(w_cal) >= 10:
            cal_n = len(w_cal)
            wc_dev = w_cal - np.mean(w_cal)
            wcss = float(np.sum(wc_dev * wc_dev))
            for L in (1, 2, 3):
                cal_rhos[L] = float(np.sum(wc_dev[L:] * wc_dev[:-L]) / wcss) if wcss > 0 else np.nan

        # L=1, 2, 3 週 + 1日ギャップ付き L=1 (step=6) を出力
        vrw4_from_theo = 1.0 + 1.5 * theo_rho_w[1] + 1.0 * theo_rho_w[2] + 0.5 * theo_rho_w[3]
        vrw4_from_nonov_mean = 1.0 + 1.5 * float(np.mean(offset_rhos[1])) + 1.0 * float(np.mean(offset_rhos[2])) + 0.5 * float(np.mean(offset_rhos[3]))

        for L, step_days, lbl in [
            (1, 5, "L=1週 (5日 vs 前5日, m=1〜9)"),
            (1, 6, "L=1週・1日ギャップ付 (m=1除外, m=2〜10)"),
            (2, 10, "L=2週 (5日 vs 2週前5日, m=6〜14)"),
            (3, 15, "L=3週 (5日 vs 3週前5日, m=11〜19)"),
        ]:
            ov_c, ov_se, ov_t = _ov_corr(step_days)
            is_gap = step_days == 6
            rows.append(
                {
                    "regime": reg_lbl,
                    "weekly_lag_label": lbl,
                    "lag_weeks": L,
                    "step_bdays": step_days,
                    "n_weeks_nonov_avg": float(np.mean(offset_n_weeks)) if offset_n_weeks else np.nan,
                    "rho_weekly_ov": ov_c,
                    "se_hac_ov": ov_se,
                    "t_stat_hac_ov": ov_t,
                    "p_val_hac_ov": _normal_two_sided_p(ov_t),
                    "rho_weekly_nonov_mean": np.nan if is_gap else float(np.mean(offset_rhos[L])),
                    "rho_weekly_nonov_min": np.nan if is_gap else float(np.min(offset_rhos[L])),
                    "rho_weekly_nonov_max": np.nan if is_gap else float(np.max(offset_rhos[L])),
                    "rho_weekly_calendar": np.nan if is_gap else cal_rhos[L],
                    "n_weeks_calendar": 0 if is_gap else cal_n,
                    "rho_weekly_theo_from_daily": np.nan if is_gap else theo_rho_w[L],
                    "w1_decomp_m1_boundary": (cov_w1_m1 / var_r5_theo) if step_days == 5 else np.nan,
                    "w1_decomp_m2_4_intraweek": (cov_w1_m2_4 / var_r5_theo) if step_days == 5 else np.nan,
                    "w1_decomp_m5_9_true_weekly": (cov_w1_m5_9 / var_r5_theo) if step_days == 5 else np.nan,
                    "w1_decomp_total": (cov_w1_tot / var_r5_theo) if step_days == 5 else np.nan,
                    "vr_w4_implied_from_theo": vrw4_from_theo if step_days == 5 else np.nan,
                    "vr_w4_implied_from_nonov": vrw4_from_nonov_mean if step_days == 5 else np.nan,
                    "vr_w4_direct_nonov_mean": float(np.mean(offset_vrw4)) if (step_days == 5 and offset_vrw4) else np.nan,
                }
            )

    return pd.DataFrame(rows)


def _configure_plot_style() -> None:
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.28
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def plot_phase1_diagnostics(
    stage_df: pd.DataFrame,
    lag_df: pd.DataFrame,
    band_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
) -> tuple[Path, Path]:
    """Phase 1 の診断用グラフ2枚（日次ラグ別プロファイル／週次ブロック間リバーサル）を出力する."""
    _configure_plot_style()
    c_navy = "#102a43"
    c_red = "#b91c1c"
    c_blue = "#1d4ed8"
    c_teal = "#0f766e"
    c_amber = "#b45309"
    c_gray = "#64748b"

    # ------------------------------------------------------------------
    # Fig 10: 日次ラグ別プロファイル (m=1..20) とラグ帯別寄与
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 11.2), gridspec_kw={"height_ratios": [1.05, 1.05, 0.95]})

    sub_post = lag_df[lag_df["regime"] == "2024/08〜2026/12"].sort_values("lag_m")
    sub_pre = lag_df[lag_df["regime"] == "2014/03〜2024/07"].sort_values("lag_m")
    ms = sub_post["lag_m"].to_numpy()

    # Panel 1: ACF rho(m) with heteroskedasticity-robust 95% band
    ax = axes[0]
    bar_cols = [c_red if v < 0 else c_blue for v in sub_post["acf_rho"]]
    ax.bar(ms - 0.16, sub_post["acf_rho"], width=0.45, color=bar_cols, alpha=0.88, label="2024/08〜2026/12 自己相関 ρ(m)")
    ax.plot(ms + 0.16, sub_pre["acf_rho"], marker="o", ms=4.5, color=c_gray, lw=1.3, ls="--", label="2014/03〜2024/07 (比較)")
    ax.fill_between(
        ms,
        -1.96 * sub_post["se_het"],
        1.96 * sub_post["se_het"],
        color=c_navy,
        alpha=0.10,
        label="±1.96×不均一分散頑健SE (帰無仮説ρ=0)",
    )
    ax.axhline(0.0, color=c_navy, lw=0.9)
    for m_val, rho_val, t_val in zip(ms, sub_post["acf_rho"], sub_post["t_stat_het"]):
        if abs(t_val) >= 1.65:
            mark = "**" if abs(t_val) >= 1.96 else "*"
            va = "top" if rho_val < 0 else "bottom"
            dy = -0.008 if rho_val < 0 else 0.008
            ax.text(m_val - 0.16, rho_val + dy, f"{rho_val:+.2f}{mark}", ha="center", va=va, fontsize=8.0, fontweight="bold", color=c_navy)
    ax.set_xticks(ms)
    ax.set_ylabel("日次自己相関 ρ(m)")
    ax.set_title("Phase 1-A：日次リターンのラグ別自己相関 ρ(m)（m = 1〜20営業日）", fontweight="bold")
    ax.legend(loc="upper right", ncol=3, fontsize=8.5, frameon=True)

    # Panel 2: VR(21)-1 への個別ラグ寄与 c_21(m) と累積和
    ax = axes[1]
    c_cols = [c_red if v < 0 else c_blue for v in sub_post["contrib_vr21"]]
    ax.bar(ms, sub_post["contrib_vr21"], width=0.55, color=c_cols, alpha=0.82, label="個別ラグ寄与 c_21(m) = 2(1-m/21)ρ(m)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ms, sub_post["cum_contrib_vr21"], marker="o", ms=5.0, color=c_navy, lw=2.0, label="累積寄与（右軸：VR(21)-1へ収束）")
    ax2.plot(ms, sub_pre["cum_contrib_vr21"], marker="s", ms=4.0, color=c_gray, lw=1.4, ls="--", label="2014/03〜2024/07 累積（右軸）")
    ax.axhline(0.0, color=c_navy, lw=0.8)
    ax.axvspan(0.5, 1.5, color="#fee2e2", alpha=0.25)
    ax.axvspan(4.5, 10.5, color="#fef3c7", alpha=0.25)
    ax.set_xticks(ms)
    ax.set_xlabel("ラグ m（営業日前）")
    ax.set_ylabel("個別ラグの VR(21)-1 寄与")
    ax2.set_ylabel("累積寄与 Σ c_21(m)")
    ax.set_title("月次分散減衰 VR(21)-1 に対する各ラグの寄与と累積推移", fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", ncol=2, fontsize=8.3, frameon=True)

    # Panel 3: ラグ帯別の VR(21)-1 寄与（レジーム横断比較）
    ax = axes[2]
    reg_order = [
        "2014/03〜2024/07",
        "2024/08〜2026/12",
        "2024/09〜2026/12",
        "2025/05〜2026/12",
        "2024/08〜2026/12 (±2%クリップ)",
    ]
    bands = [
        ("1_m=1 (翌日)", "m=1 (翌日)", c_red),
        ("2_m=2-4 (週内)", "m=2〜4 (週内)", c_amber),
        ("3_m=5-10 (1-2週)", "m=5〜10 (1〜2週)", c_teal),
        ("4_m=11-20 (2-4週)", "m=11〜20 (2〜4週)", c_blue),
    ]
    x = np.arange(len(reg_order))
    w = 0.19
    for idx_b, (b_key, b_lbl, b_col) in enumerate(bands):
        vals = []
        for reg in reg_order:
            hit = band_df[(band_df["regime"] == reg) & (band_df["lag_band"] == b_key)]
            vals.append(float(hit["contrib_vr21"].iloc[0]) if not hit.empty else 0.0)
        ax.bar(x + (idx_b - 1.5) * w, vals, width=w, color=b_col, alpha=0.88, label=b_lbl)
    # 合計ライン
    tots = [float(band_df[band_df["regime"] == reg]["vr21_minus_1_bartlett"].iloc[0]) for reg in reg_order]
    ax.plot(x, tots, marker="o", ms=6.0, color=c_navy, lw=1.8, label="合計 VR(21)-1")
    for i, tv in enumerate(tots):
        ax.text(i, tv - 0.03, f"{tv:+.2f}", ha="center", va="top", fontsize=8.8, fontweight="bold", color=c_navy)
    ax.axhline(0.0, color=c_navy, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["〜2024/07", "2024/08〜", "2024/09〜\n(8月除外)", "2025/05〜\n(両ショック後)", "2024/08〜\n(±2%クリップ)"], fontsize=9.0)
    ax.set_ylabel("VR(21) - 1 への寄与")
    ax.set_title("ラグ帯別寄与の期間・外れ値頑健性比較", fontweight="bold")
    ax.legend(loc="lower left", ncol=5, fontsize=8.2, frameon=True)

    fig.tight_layout()
    p1 = FIGURES_DIR / "fig10_phase1_daily_lag_profile.png"
    fig.savefig(p1, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 11: Stage 1 / Stage 2 段階的減衰 ＆ 週次ブロック間リバーサル
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))

    # Left: 年率ボラの2段階減衰 (日次 -> 週次 -> 月次)
    ax = axes[0]
    st_regs = ["2014/03〜2024/07", "2024/08〜2026/12", "2024/09〜2026/12", "2025/05〜2026/12"]
    st_lbls = ["〜24/07", "24/08〜", "24/09〜", "25/05〜"]
    x = np.arange(len(st_regs))
    w = 0.25
    v1 = [float(stage_df[stage_df["regime"] == r]["vol_1d_ann"].iloc[0]) * 100 for r in st_regs]
    v5 = [float(stage_df[stage_df["regime"] == r]["vol_5d_ov_ann"].iloc[0]) * 100 for r in st_regs]
    v21 = [float(stage_df[stage_df["regime"] == r]["vol_21d_ov_ann"].iloc[0]) * 100 for r in st_regs]
    ax.bar(x - w, v1, width=w, color=c_navy, label="日次 (k=1)")
    ax.bar(x, v5, width=w, color=c_blue, label="週次相当 (k=5)")
    ax.bar(x + w, v21, width=w, color=c_red, label="月次相当 (k=21)")
    for i in range(len(st_regs)):
        ax.text(i - w, v1[i] + 0.4, f"{v1[i]:.1f}", ha="center", va="bottom", fontsize=8.3, color=c_navy, fontweight="bold")
        ax.text(i, v5[i] + 0.4, f"{v5[i]:.1f}", ha="center", va="bottom", fontsize=8.3, color=c_blue, fontweight="bold")
        ax.text(i + w, v21[i] + 0.4, f"{v21[i]:.1f}", ha="center", va="bottom", fontsize=8.3, color=c_red, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(st_lbls, fontsize=9.5)
    ax.set_ylim(0, 27.5)
    ax.set_ylabel("年率ボラティリティ (%)")
    ax.set_title("Stage 1（日次→週次）と Stage 2（週次→月次）の減衰", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.6, frameon=True)

    # Right: 週次ブロック間自己相関（L=1, 1日ギャップ付L=1, L=2, L=3）と L=1のm別内訳
    ax = axes[1]
    w_post = weekly_df[weekly_df["regime"] == "2024/08〜2026/12"].copy()
    w_pre = weekly_df[weekly_df["regime"] == "2014/03〜2024/07"].copy()
    x2 = np.arange(len(w_post))
    x2_lbls = ["L=1週\n(通常)", "L=1週\n(1日ギャップ\nm=1除外)", "L=2週\n(2週前)", "L=3週\n(3週前)"]
    vals_p = w_post["rho_weekly_ov"].to_numpy()
    ses_p = w_post["se_hac_ov"].to_numpy()
    vals_pre = w_pre["rho_weekly_ov"].to_numpy()
    cols_w = [c_red if v < 0 else c_blue for v in vals_p]
    ax.bar(x2 - 0.16, vals_p, width=0.36, yerr=1.96 * ses_p, capsize=4, color=cols_w, alpha=0.86, label="2024/08〜2026/12 (±1.96 HAC SE)")
    ax.bar(x2 + 0.20, vals_pre, width=0.28, color=c_gray, alpha=0.55, label="2014/03〜2024/07 (比較)")
    for i, (vp, tp) in enumerate(zip(vals_p, w_post["t_stat_hac_ov"])):
        va = "top" if vp < 0 else "bottom"
        dy = -0.025 if vp < 0 else 0.025
        ax.text(i - 0.16, vp + dy, f"{vp:+.2f}\n(t={tp:+.1f})", ha="center", va=va, fontsize=8.2, fontweight="bold", color=c_navy)
    ax.axhline(0.0, color=c_navy, lw=0.9)
    ax.set_xticks(x2)
    ax.set_xticklabels(x2_lbls, fontsize=8.8)
    ax.set_ylabel("週次(5営業日)ブロック自己相関 ρ_W")
    ax.set_title("Phase 1-B：週次ブロック間リバーサルと隣接日除外検証", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.tight_layout()
    p2 = FIGURES_DIR / "fig11_phase1_weekly_block_reversal.png"
    fig.savefig(p2, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p1, p2


def main() -> None:
    """Phase 1 の全集計・図表出力およびコンソール検証を実行する."""
    ensure_output_dirs()
    audit_path = DATA_DIR / "topix_openclose_audit.csv"
    weekly_path = DATA_DIR / "topix_weekly_audit.csv"
    if not audit_path.exists() or not weekly_path.exists():
        raise FileNotFoundError("監査パネルが見つかりません．先に run_all および frequency_analysis を実行してください．")

    panel_df = pd.read_csv(audit_path, parse_dates=["Date"])
    elig = panel_df.loc[panel_df["is_eligible_return"]].copy()
    weekly_cal_df = pd.read_csv(weekly_path, parse_dates=["end_date"])

    stage_df = compute_stage_vol_decay(elig)
    lag_df, band_df = compute_daily_lag_profile(elig, max_lag=20)
    weekly_df = compute_weekly_block_reversal(elig, weekly_cal_df)

    outputs = {
        "25_phase1_stage_vol_decay.csv": stage_df,
        "26_phase1_daily_lag_acf_pacf_vr.csv": lag_df,
        "27_phase1_lag_band_summary.csv": band_df,
        "28_phase1_weekly_block_reversal.csv": weekly_df,
    }
    for fname, tbl in outputs.items():
        tbl.to_csv(TABLES_DIR / fname, index=False, encoding="utf-8-sig")

    p1, p2 = plot_phase1_diagnostics(stage_df, lag_df, band_df, weekly_df)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print("=== [1] Stage-by-Stage Volatility Decay (Daily -> Weekly -> Monthly) ===")
    print(
        stage_df[
            [
                "regime",
                "n_obs",
                "vol_1d_ann",
                "vol_5d_ov_ann",
                "vol_21d_ov_ann",
                "diff_5d_minus_1d_pt",
                "diff_21d_minus_5d_pt",
                "stage1_vol_ratio_5_over_1",
                "stage2_vol_ratio_21_over_5",
                "vr_5d_ov",
                "vr_21d_ov",
                "vr_stage2_21_over_5",
            ]
        ].to_string(index=False)
    )

    print("\n=== [2] Daily Lag Profile m=1..20 (2024/08〜2026/12) ===")
    l_post = lag_df[lag_df["regime"] == "2024/08〜2026/12"]
    print(
        l_post[
            [
                "lag_m",
                "acf_rho",
                "se_het",
                "t_stat_het",
                "p_val_het",
                "pacf",
                "ar20_beta",
                "ar20_t_hc3",
                "contrib_vr5",
                "contrib_vr21",
                "cum_contrib_vr21",
                "share_of_vr21_minus_1",
            ]
        ].to_string(index=False)
    )

    print("\n=== [3] Lag Band Contribution to VR(21)-1 Across Regimes ===")
    print(
        band_df[
            [
                "regime",
                "lag_band",
                "mean_acf_rho",
                "contrib_vr5",
                "contrib_vr21",
                "share_vr21",
                "vr21_minus_1_bartlett",
                "vr21_minus_1_overlap",
                "boundary_diff_vr21",
            ]
        ].to_string(index=False)
    )

    print("\n=== [4] Weekly-on-Weekly Block Reversal & m=1/2-4/5-9 Decomposition ===")
    print(
        weekly_df[
            [
                "regime",
                "weekly_lag_label",
                "rho_weekly_ov",
                "se_hac_ov",
                "t_stat_hac_ov",
                "rho_weekly_nonov_mean",
                "rho_weekly_calendar",
                "w1_decomp_m1_boundary",
                "w1_decomp_m2_4_intraweek",
                "w1_decomp_m5_9_true_weekly",
                "vr_w4_implied_from_theo",
                "vr_w4_direct_nonov_mean",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved figures: {p1.name}, {p2.name}")


if __name__ == "__main__":
    main()
