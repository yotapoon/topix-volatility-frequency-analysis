"""Phase 2: 2つの主要リバーサル時間軸（翌日 m=1 vs 翌週 L=1週）の3要因並列分解スクリプト.

目的:
  Phase 1 で特定された頻度間ボラティリティ乖離の2大発生源:
    - Scale A: 翌日リバーサル（日次ラグ m=1，ρ_D(1) = Corr(r_t, r_{t-1})）
    - Scale B: 翌週リバーサル（週次ラグ L=1週，ρ_W(1) = Corr(R^(5)_t, R^(5)_{t-5})）
      （参考監査として m=1 を除外した1日ギャップ付き週次 Corr(R^(5)_t, R^(5)_{t-6}) も併記）
  の双方に対し，完全に同一の数理フレームワークで以下の3要因を分解・比較する.
    ① 時間帯（夜間 ON vs 日中 ID）: 4成分厳密寄与分解 ＋ 同時重回帰戻し率（HAC SE）
    ② タイミング（大幅変動 vs 平時）: 厳密寄与分解 ＋ 条件付き戻し率（HAC SE）
       （日次 |r|>=2%，週次 |R^(5)|>=3%・4% およびショック月24/08・25/04判定）
    ③ 方向（下落 vs 上昇，＋4区分クロス）: 厳密寄与分解 ＋ 条件付き戻し率（HAC SE）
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

from src.config import DATA_DIR, FIGURES_DIR, TABLES_DIR, ensure_output_dirs


def _normal_two_sided_p(z: float) -> float:
    if not np.isfinite(z):
        return np.nan
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _ols_hac(y: np.ndarray, X: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """OLS推定量およびNewey-West (Bartlettカーネル) HAC標準誤差を算出する."""
    n, _ = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    xu = X * resid[:, None]

    S = xu.T @ xu
    L = min(max_lag, n - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma = xu[lag:].T @ xu[:-lag]
        S = S + w * (gamma + gamma.T)

    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return beta, se


def _regime_dfs(elig: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    d = elig["Date"]
    return [
        ("2014/03〜2024/07", elig.loc[d <= pd.Timestamp("2024-07-31")].copy().reset_index(drop=True)),
        ("2024/08〜2026/12", elig.loc[d >= pd.Timestamp("2024-08-01")].copy().reset_index(drop=True)),
        ("2024/09〜2026/12", elig.loc[d >= pd.Timestamp("2024-09-01")].copy().reset_index(drop=True)),
        ("2025/05〜2026/12", elig.loc[d >= pd.Timestamp("2025-05-01")].copy().reset_index(drop=True)),
    ]


def _build_scale_pairs(sub: pd.DataFrame, scale_key: str) -> dict[str, np.ndarray]:
    """Scale A (翌日 m=1), Scale B (翌週 L=1週), Scale B_gap1 (1日ギャップ週次) の (X, Y) ペアを生成する."""
    r_cc = sub["log_ret_cc"].to_numpy(dtype=float)
    r_on = sub["log_ret_on"].to_numpy(dtype=float)
    r_id = sub["log_ret_id"].to_numpy(dtype=float)
    dates = sub["Date"].to_numpy()

    if scale_key == "ScaleA_NextDay_m1":
        # X: t-1, Y: t
        x_cc, y_cc = r_cc[:-1], r_cc[1:]
        x_on, y_on = r_on[:-1], r_on[1:]
        x_id, y_id = r_id[:-1], r_id[1:]
        x_end_dates = dates[:-1]
        hac_lag = 0
        ext_thr = 0.02
        ext_thr_alt = 0.03
    else:
        # 5営業日累積ブロック（対数収益率なので R5_CC = R5_ON + R5_ID が厳密成立）
        r5_cc = pd.Series(r_cc).rolling(5).sum().dropna().to_numpy(dtype=float)
        r5_on = pd.Series(r_on).rolling(5).sum().dropna().to_numpy(dtype=float)
        r5_id = pd.Series(r_id).rolling(5).sum().dropna().to_numpy(dtype=float)
        r5_dates = dates[4:]
        step = 5 if scale_key == "ScaleB_NextWeek_L1" else 6  # gap1: step=6 (m=1除外)
        x_cc, y_cc = r5_cc[:-step], r5_cc[step:]
        x_on, y_on = r5_on[:-step], r5_on[step:]
        x_id, y_id = r5_id[:-step], r5_id[step:]
        x_end_dates = r5_dates[:-step]
        hac_lag = 4
        ext_thr = 0.03
        ext_thr_alt = 0.04

    return {
        "x_cc": x_cc,
        "y_cc": y_cc,
        "x_on": x_on,
        "y_on": y_on,
        "x_id": x_id,
        "y_id": y_id,
        "x_dates": pd.to_datetime(x_end_dates),
        "hac_lag": hac_lag,
        "ext_thr": ext_thr,
        "ext_thr_alt": ext_thr_alt,
    }


def _run_axis1_time(reg_lbl: str, scale_key: str, p: dict) -> list[dict]:
    """切り口①（時間帯：ON vs ID）の4成分厳密寄与分解および同時重回帰戻し率を算出する."""
    x_cc, y_cc = p["x_cc"], p["y_cc"]
    x_on, y_on = p["x_on"], p["y_on"]
    x_id, y_id = p["x_id"], p["y_id"]
    hac_lag = p["hac_lag"]
    n = len(x_cc)

    dx_cc = x_cc - np.mean(x_cc)
    dy_cc = y_cc - np.mean(y_cc)
    dx_on = x_on - np.mean(x_on)
    dy_on = y_on - np.mean(y_on)
    dx_id = x_id - np.mean(x_id)
    dy_id = y_id - np.mean(y_id)

    denom = math.sqrt(float(np.sum(dx_cc * dx_cc) * np.sum(dy_cc * dy_cc)))
    rho_tot = float(np.sum(dx_cc * dy_cc)) / denom

    c_on_on = float(np.sum(dx_on * dy_on)) / denom
    c_id_id = float(np.sum(dx_id * dy_id)) / denom
    c_id_on = float(np.sum(dx_id * dy_on)) / denom
    c_on_id = float(np.sum(dx_on * dy_id)) / denom
    id_diff = (c_on_on + c_id_id + c_id_on + c_on_id) - rho_tot

    # 同時重回帰: dy_cc = a + b_on * dx_on + b_id * dx_id + e (さらに応答側 dy_on, dy_id 別も算出)
    X_reg = np.column_stack([np.ones(n), dx_on, dx_id])
    b_cc, se_cc = _ols_hac(dy_cc, X_reg, max_lag=hac_lag)
    b_on_resp, se_on_resp = _ols_hac(dy_on, X_reg, max_lag=hac_lag)
    b_id_resp, se_id_resp = _ols_hac(dy_id, X_reg, max_lag=hac_lag)

    # 単一レコードに4成分寄与と重回帰戻し率を格納
    rev_on = -float(b_cc[1])
    se_rev_on = float(se_cc[1])
    t_rev_on = rev_on / se_rev_on if se_rev_on > 0 else np.nan

    rev_id = -float(b_cc[2])
    se_rev_id = float(se_cc[2])
    t_rev_id = rev_id / se_rev_id if se_rev_id > 0 else np.nan

    return [
        {
            "regime": reg_lbl,
            "scale": scale_key,
            "n_pairs": n,
            "rho_total": rho_tot,
            "contrib_on_to_on": c_on_on,
            "contrib_id_to_id": c_id_id,
            "contrib_id_to_on": c_id_on,
            "contrib_on_to_id": c_on_id,
            "share_on_to_on": c_on_on / rho_tot if abs(rho_tot) > 1e-8 else np.nan,
            "share_id_to_id": c_id_id / rho_tot if abs(rho_tot) > 1e-8 else np.nan,
            "share_id_to_on": c_id_on / rho_tot if abs(rho_tot) > 1e-8 else np.nan,
            "share_on_to_id": c_on_id / rho_tot if abs(rho_tot) > 1e-8 else np.nan,
            "share_from_id_total": (c_id_id + c_id_on) / rho_tot if abs(rho_tot) > 1e-8 else np.nan,
            "share_from_on_total": (c_on_on + c_on_id) / rho_tot if abs(rho_tot) > 1e-8 else np.nan,
            "share_into_id_total": (c_id_id + c_on_id) / rho_tot if abs(rho_tot) > 1e-8 else np.nan,
            "share_into_on_total": (c_on_on + c_id_on) / rho_tot if abs(rho_tot) > 1e-8 else np.nan,
            "identity_diff": id_diff,
            "rev_rate_from_on": rev_on,
            "se_hac_from_on": se_rev_on,
            "t_stat_from_on": t_rev_on,
            "p_val_from_on": _normal_two_sided_p(t_rev_on),
            "rev_rate_from_id": rev_id,
            "se_hac_from_id": se_rev_id,
            "t_stat_from_id": t_rev_id,
            "p_val_from_id": _normal_two_sided_p(t_rev_id),
            # 応答時間帯別の分解（-b_on_resp[2] = 前期IDに対する翌期ONの戻し率 など）
            "rev_id_to_on": -float(b_on_resp[2]),
            "t_id_to_on": (-float(b_on_resp[2]) / float(se_on_resp[2])) if se_on_resp[2] > 0 else np.nan,
            "rev_id_to_id": -float(b_id_resp[2]),
            "t_id_to_id": (-float(b_id_resp[2]) / float(se_id_resp[2])) if se_id_resp[2] > 0 else np.nan,
            "rev_on_to_on": -float(b_on_resp[1]),
            "t_on_to_on": (-float(b_on_resp[1]) / float(se_on_resp[1])) if se_on_resp[1] > 0 else np.nan,
            "rev_on_to_id": -float(b_id_resp[1]),
            "t_on_to_id": (-float(b_id_resp[1]) / float(se_id_resp[1])) if se_id_resp[1] > 0 else np.nan,
        }
    ]


def _decompose_rho_by_groups(
    reg_lbl: str,
    scale_key: str,
    axis_name: str,
    split_type: str,
    p: dict,
    groups: list[tuple[str, np.ndarray]],
) -> list[dict]:
    """相関係数 rho(1) を起点属性グループへ厳密寄与分解し，各グループの1%あたり戻し率（HAC SE）を算出する."""
    x_cc, y_cc = p["x_cc"], p["y_cc"]
    hac_lag = p["hac_lag"]
    n = len(x_cc)
    dx = x_cc - np.mean(x_cc)
    dy = y_cc - np.mean(y_cc)

    ss_x = float(np.sum(dx * dx))
    ss_y = float(np.sum(dy * dy))
    denom = math.sqrt(ss_x * ss_y)
    rho_tot = float(np.sum(dx * dy)) / denom

    out = []
    sum_contrib = 0.0
    for grp_lbl, mask in groups:
        n_g = int(np.sum(mask))
        pct_obs = float(np.mean(mask))
        contrib = float(np.sum(dx[mask] * dy[mask])) / denom if n_g > 0 else 0.0
        sum_contrib += contrib
        var_share_x = float(np.sum(dx[mask] * dx[mask])) / ss_x if ss_x > 0 else np.nan

        if n_g >= 5 and float(np.sum(dx[mask] ** 2)) > 1e-12:
            x_g = np.where(mask, dx, 0.0).reshape(-1, 1)
            b_g, se_g = _ols_hac(dy, x_g, max_lag=hac_lag)
            rev_rate = -float(b_g[0])
            se_rate = float(se_g[0])
            t_val = rev_rate / se_rate if se_rate > 0 else np.nan
            # 方向一致率（ドリフト控除後・生リターン）
            sign_x = np.sign(x_cc[mask])
            hit_dm = float(np.mean((-sign_x * dy[mask]) > 0))
            hit_raw = float(np.mean((-sign_x * y_cc[mask]) > 0))
            mean_x = float(np.mean(x_cc[mask]))
            mean_rev_dm = float(np.mean(-sign_x * dy[mask]))
        else:
            rev_rate = se_rate = t_val = hit_dm = hit_raw = mean_x = mean_rev_dm = np.nan

        out.append(
            {
                "regime": reg_lbl,
                "scale": scale_key,
                "axis": axis_name,
                "split_type": split_type,
                "group": grp_lbl,
                "n_total": n,
                "n_group": n_g,
                "pct_obs": pct_obs,
                "var_share_x": var_share_x,
                "rho_total": rho_tot,
                "contrib_to_rho": contrib,
                "share_of_rho": contrib / rho_tot if abs(rho_tot) > 1e-8 else np.nan,
                "reversion_rate": rev_rate,
                "se_hac": se_rate,
                "t_stat_hac": t_val,
                "p_val_hac": _normal_two_sided_p(t_val),
                "mean_x_ret": mean_x,
                "mean_rev_demeaned": mean_rev_dm,
                "hit_rate_rev_demeaned": hit_dm,
                "hit_rate_rev_raw": hit_raw,
            }
        )

    id_diff = sum_contrib - rho_tot
    for row in out:
        row["identity_diff"] = id_diff
    return out


def run_phase2_analysis(elig: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Phase 2 の3軸（時間帯・タイミング・方向）全集計を Scale A / Scale B 並列で実行する."""
    time_rows: list[dict] = []
    timing_rows: list[dict] = []
    dir_rows: list[dict] = []

    scales = ["ScaleA_NextDay_m1", "ScaleB_NextWeek_L1", "ScaleB_NextWeek_Gap1"]

    for reg_lbl, sub in _regime_dfs(elig):
        for sc in scales:
            p = _build_scale_pairs(sub, sc)
            x_cc = p["x_cc"]
            x_dates = p["x_dates"]
            thr = p["ext_thr"]
            thr_alt = p["ext_thr_alt"]

            # ① 時間帯
            time_rows.extend(_run_axis1_time(reg_lbl, sc, p))

            # ② タイミング（標準閾値：日次2% / 週次3%，高閾値：日次3% / 週次4%，およびショック月判定）
            m_ext = np.abs(x_cc) >= thr
            timing_rows.extend(
                _decompose_rho_by_groups(
                    reg_lbl,
                    sc,
                    "2_Timing",
                    f"Main_Thr_{int(thr*100)}pct",
                    p,
                    [("Extreme", m_ext), ("Normal", ~m_ext)],
                )
            )
            m_ext_alt = np.abs(x_cc) >= thr_alt
            timing_rows.extend(
                _decompose_rho_by_groups(
                    reg_lbl,
                    sc,
                    "2_Timing",
                    f"Alt_Thr_{int(thr_alt*100)}pct",
                    p,
                    [("Extreme_Alt", m_ext_alt), ("Normal_Alt", ~m_ext_alt)],
                )
            )
            m_shock = (
                ((x_dates >= pd.Timestamp("2024-08-01")) & (x_dates <= pd.Timestamp("2024-08-31")))
                | ((x_dates >= pd.Timestamp("2025-04-01")) & (x_dates <= pd.Timestamp("2025-04-30")))
            )
            timing_rows.extend(
                _decompose_rho_by_groups(
                    reg_lbl,
                    sc,
                    "2_Timing",
                    "ShockMonths_2408_2504",
                    p,
                    [("ShockMonths", m_shock), ("OtherMonths", ~m_shock)],
                )
            )

            # ③ 方向（2区分：下落 vs 上昇，および4区分クロス）
            m_down = x_cc < 0.0
            dir_rows.extend(
                _decompose_rho_by_groups(
                    reg_lbl,
                    sc,
                    "3_Direction",
                    "2Way_Down_vs_Up",
                    p,
                    [("Down (r<0)", m_down), ("Up (r>=0)", ~m_down)],
                )
            )
            dir_rows.extend(
                _decompose_rho_by_groups(
                    reg_lbl,
                    sc,
                    "3_Direction",
                    f"4Buckets_Thr_{int(thr*100)}pct",
                    p,
                    [
                        ("Drop", x_cc <= -thr),
                        ("Mild_Down", (x_cc > -thr) & (x_cc < 0.0)),
                        ("Mild_Up", (x_cc >= 0.0) & (x_cc < thr)),
                        ("Rally", x_cc >= thr),
                    ],
                )
            )

    return pd.DataFrame(time_rows), pd.DataFrame(timing_rows), pd.DataFrame(dir_rows)


def _configure_plot_style() -> None:
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.28
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def plot_phase2_matrix(
    time_df: pd.DataFrame, timing_df: pd.DataFrame, dir_df: pd.DataFrame
) -> Path:
    """Phase 2 診断図: 翌日(m=1) vs 翌週(L=1週) の3軸並列比較（3行×2列）を出力する."""
    _configure_plot_style()
    c_navy = "#102a43"
    c_red = "#b91c1c"
    c_blue = "#1d4ed8"
    c_teal = "#0f766e"
    c_amber = "#b45309"

    reg = "2024/08〜2026/12"
    scales = [
        ("ScaleA_NextDay_m1", "翌日 (m=1)"),
        ("ScaleB_NextWeek_L1", "翌週 (L=1週)"),
        ("ScaleB_NextWeek_Gap1", "翌週(1日ギャップ)"),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(11.8, 12.2))

    # --- Row 1: ① 時間帯 (ON vs ID) ---
    t_sub = time_df[time_df["regime"] == reg].set_index("scale").reindex([s[0] for s in scales])
    x = np.arange(len(scales))
    w = 0.19

    ax = axes[0, 0]
    ax.bar(x - 1.5 * w, t_sub["contrib_on_to_on"], width=w, color=c_blue, label="ON→ON")
    ax.bar(x - 0.5 * w, t_sub["contrib_id_to_id"], width=w, color=c_red, label="ID→ID")
    ax.bar(x + 0.5 * w, t_sub["contrib_id_to_on"], width=w, color=c_teal, label="ID→ON")
    ax.bar(x + 1.5 * w, t_sub["contrib_on_to_id"], width=w, color=c_amber, label="ON→ID")
    ax.plot(x, t_sub["rho_total"], marker="o", ms=6.0, color=c_navy, lw=1.8, label="合計 ρ(1)")
    for i, rv in enumerate(t_sub["rho_total"]):
        ax.text(i, rv - 0.015, f"{rv:+.2f}", ha="center", va="top", fontsize=8.8, fontweight="bold", color=c_navy, bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.6})
    ax.axhline(0.0, color=c_navy, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in scales], fontsize=9.2)
    ax.set_ylabel("自己相関 ρ(1) への寄与")
    ax.set_title("①時間帯：ρ(1) の4成分厳密寄与分解", fontweight="bold")
    ax.legend(loc="lower left", ncol=3, fontsize=8.0, frameon=True)

    ax = axes[0, 1]
    w2 = 0.30
    v_id = t_sub["rev_rate_from_id"].to_numpy() * 100
    s_id = t_sub["se_hac_from_id"].to_numpy() * 100
    v_on = t_sub["rev_rate_from_on"].to_numpy() * 100
    s_on = t_sub["se_hac_from_on"].to_numpy() * 100
    ax.bar(x - w2 / 2, v_id, width=w2, yerr=s_id, capsize=3.5, color=c_red, alpha=0.88, label="前期日中(ID) 1%あたり")
    ax.bar(x + w2 / 2, v_on, width=w2, yerr=s_on, capsize=3.5, color=c_blue, alpha=0.88, label="前期夜間(ON) 1%あたり")
    for i in range(len(scales)):
        ax.text(i - w2 / 2, v_id[i] + (s_id[i] + 2 if v_id[i] >= 0 else -s_id[i] - 2), f"{v_id[i]:+.0f}%", ha="center", va="bottom" if v_id[i] >= 0 else "top", fontsize=8.4, fontweight="bold", color=c_red)
        ax.text(i + w2 / 2, v_on[i] + (s_on[i] + 2 if v_on[i] >= 0 else -s_on[i] - 2), f"{v_on[i]:+.0f}%", ha="center", va="bottom" if v_on[i] >= 0 else "top", fontsize=8.4, fontweight="bold", color=c_blue)
    ax.axhline(0.0, color=c_navy, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in scales], fontsize=9.2)
    ax.set_ylabel("1%変動あたりの戻し率 (%) [±1SE]")
    ax.set_title("①時間帯：前期1%変動あたりの戻し率（同時重回帰）", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    # --- Row 2: ② タイミング (Extreme vs Normal) ---
    ax = axes[1, 0]
    c_ext, c_nrm, c_tot = [], [], []
    r_ext, s_ext, r_nrm, s_nrm = [], [], [], []
    for sc, _ in scales:
        thr_lbl = "Main_Thr_2pct" if sc == "ScaleA_NextDay_m1" else "Main_Thr_3pct"
        s2 = timing_df[(timing_df["regime"] == reg) & (timing_df["scale"] == sc) & (timing_df["split_type"] == thr_lbl)]
        re = s2[s2["group"] == "Extreme"].iloc[0]
        rn = s2[s2["group"] == "Normal"].iloc[0]
        c_ext.append(float(re["contrib_to_rho"]))
        c_nrm.append(float(rn["contrib_to_rho"]))
        c_tot.append(float(re["rho_total"]))
        r_ext.append(float(re["reversion_rate"]) * 100)
        s_ext.append(float(re["se_hac"]) * 100)
        r_nrm.append(float(rn["reversion_rate"]) * 100)
        s_nrm.append(float(rn["se_hac"]) * 100)

    ax.bar(x - w2 / 2, c_ext, width=w2, color=c_navy, alpha=0.9, label="大幅変動 (日≥2%/週≥3%)")
    ax.bar(x + w2 / 2, c_nrm, width=w2, color=c_teal, alpha=0.9, label="通常 (日<2%/週<3%)")
    ax.plot(x, c_tot, marker="o", ms=6.0, color=c_red, lw=1.8, label="合計 ρ(1)")
    for i, rv in enumerate(c_tot):
        ax.text(i, rv - 0.015, f"{rv:+.2f}", ha="center", va="top", fontsize=8.8, fontweight="bold", color=c_red, bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.6})
    ax.axhline(0.0, color=c_navy, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in scales], fontsize=9.2)
    ax.set_ylabel("自己相関 ρ(1) への寄与")
    ax.set_title("②タイミング：ρ(1) の大幅変動・通常別寄与分解", fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.2, frameon=True)

    ax = axes[1, 1]
    ax.bar(x - w2 / 2, r_ext, width=w2, yerr=s_ext, capsize=3.5, color=c_navy, alpha=0.88, label="大幅変動 1%あたり")
    ax.bar(x + w2 / 2, r_nrm, width=w2, yerr=s_nrm, capsize=3.5, color=c_teal, alpha=0.88, label="通常 1%あたり")
    for i in range(len(scales)):
        ax.text(i - w2 / 2, r_ext[i] + s_ext[i] + 2, f"{r_ext[i]:+.0f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=c_navy)
        ax.text(i + w2 / 2, r_nrm[i] + s_nrm[i] + 2, f"{r_nrm[i]:+.0f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=c_teal)
    ax.axhline(0.0, color=c_navy, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in scales], fontsize=9.2)
    ax.set_ylabel("1%変動あたりの戻し率 (%) [±1SE]")
    ax.set_title("②タイミング：大幅変動 vs 通常の1%あたり戻し率", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    # --- Row 3: ③ 方向 (Down vs Up) ---
    ax = axes[2, 0]
    c_dn, c_up, c_dt = [], [], []
    r_dn, s_dn, r_up, s_up = [], [], [], []
    for sc, _ in scales:
        s3 = dir_df[(dir_df["regime"] == reg) & (dir_df["scale"] == sc) & (dir_df["split_type"] == "2Way_Down_vs_Up")]
        rd = s3[s3["group"] == "Down (r<0)"].iloc[0]
        ru = s3[s3["group"] == "Up (r>=0)"].iloc[0]
        c_dn.append(float(rd["contrib_to_rho"]))
        c_up.append(float(ru["contrib_to_rho"]))
        c_dt.append(float(rd["rho_total"]))
        r_dn.append(float(rd["reversion_rate"]) * 100)
        s_dn.append(float(rd["se_hac"]) * 100)
        r_up.append(float(ru["reversion_rate"]) * 100)
        s_up.append(float(ru["se_hac"]) * 100)

    ax.bar(x - w2 / 2, c_dn, width=w2, color=c_red, alpha=0.9, label="下落起点 (r<0)")
    ax.bar(x + w2 / 2, c_up, width=w2, color=c_blue, alpha=0.9, label="上昇起点 (r≥0)")
    ax.plot(x, c_dt, marker="o", ms=6.0, color=c_navy, lw=1.8, label="合計 ρ(1)")
    for i, rv in enumerate(c_dt):
        ax.text(i, rv - 0.015, f"{rv:+.2f}", ha="center", va="top", fontsize=8.8, fontweight="bold", color=c_navy, bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 0.6})
    ax.axhline(0.0, color=c_navy, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in scales], fontsize=9.2)
    ax.set_ylabel("自己相関 ρ(1) への寄与")
    ax.set_title("③方向：ρ(1) の下落・上昇起点別寄与分解", fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.2, frameon=True)

    ax = axes[2, 1]
    ax.bar(x - w2 / 2, r_dn, width=w2, yerr=s_dn, capsize=3.5, color=c_red, alpha=0.88, label="下落起点 1%あたり")
    ax.bar(x + w2 / 2, r_up, width=w2, yerr=s_up, capsize=3.5, color=c_blue, alpha=0.88, label="上昇起点 1%あたり")
    for i in range(len(scales)):
        ax.text(i - w2 / 2, r_dn[i] + (s_dn[i] + 2 if r_dn[i] >= 0 else -s_dn[i] - 2), f"{r_dn[i]:+.0f}%", ha="center", va="bottom" if r_dn[i] >= 0 else "top", fontsize=8.4, fontweight="bold", color=c_red)
        ax.text(i + w2 / 2, r_up[i] + (s_up[i] + 2 if r_up[i] >= 0 else -s_up[i] - 2), f"{r_up[i]:+.0f}%", ha="center", va="bottom" if r_up[i] >= 0 else "top", fontsize=8.4, fontweight="bold", color=c_blue)
    ax.axhline(0.0, color=c_navy, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in scales], fontsize=9.2)
    ax.set_ylabel("1%変動あたりの戻し率 (%) [±1SE]")
    ax.set_title("③方向：下落 vs 上昇の1%あたり戻し率", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.suptitle("Phase 2：翌日（m=1）vs 翌週（L=1週）リバーサルの3要因並列分解（2024/08〜2026/12）", fontsize=13.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_p = FIGURES_DIR / "fig12_phase2_two_scale_3axes.png"
    fig.savefig(out_p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_p


def main() -> None:
    """Phase 2 の全集計・図表出力およびコンソール検証を実行する."""
    ensure_output_dirs()
    audit_path = DATA_DIR / "topix_openclose_audit.csv"
    if not audit_path.exists():
        raise FileNotFoundError(f"監査パネルが見つかりません: {audit_path}")

    panel_df = pd.read_csv(audit_path, parse_dates=["Date"])
    elig = panel_df.loc[panel_df["is_eligible_return"]].copy()

    time_df, timing_df, dir_df = run_phase2_analysis(elig)

    outputs = {
        "29_phase2_axis1_time_two_scales.csv": time_df,
        "30_phase2_axis2_timing_two_scales.csv": timing_df,
        "31_phase2_axis3_direction_two_scales.csv": dir_df,
    }
    for fname, tbl in outputs.items():
        tbl.to_csv(TABLES_DIR / fname, index=False, encoding="utf-8-sig")

    fig_p = plot_phase2_matrix(time_df, timing_df, dir_df)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    print("=== [1] Axis 1: Time-of-Day Decomposition (2024/08〜2026/12 & 2025/05〜2026/12) ===")
    t_show = time_df[time_df["regime"].isin(["2014/03〜2024/07", "2024/08〜2026/12", "2025/05〜2026/12"])]
    print(
        t_show[
            [
                "regime",
                "scale",
                "rho_total",
                "contrib_on_to_on",
                "contrib_id_to_id",
                "contrib_id_to_on",
                "contrib_on_to_id",
                "rev_rate_from_id",
                "t_stat_from_id",
                "rev_rate_from_on",
                "t_stat_from_on",
                "identity_diff",
            ]
        ].to_string(index=False)
    )

    print("\n=== [2] Axis 2: Timing Decomposition (2024/08〜2026/12 & 2025/05〜2026/12) ===")
    m_show = timing_df[
        timing_df["regime"].isin(["2024/08〜2026/12", "2025/05〜2026/12"])
        & timing_df["split_type"].isin(["Main_Thr_2pct", "Main_Thr_3pct", "ShockMonths_2408_2504"])
    ]
    print(
        m_show[
            [
                "regime",
                "scale",
                "split_type",
                "group",
                "n_group",
                "pct_obs",
                "var_share_x",
                "contrib_to_rho",
                "share_of_rho",
                "reversion_rate",
                "t_stat_hac",
            ]
        ].to_string(index=False)
    )

    print("\n=== [3] Axis 3: Direction Decomposition (2024/08〜2026/12 & 2025/05〜2026/12) ===")
    d_show = dir_df[dir_df["regime"].isin(["2024/08〜2026/12", "2025/05〜2026/12"])]
    print(
        d_show[
            [
                "regime",
                "scale",
                "split_type",
                "group",
                "n_group",
                "contrib_to_rho",
                "share_of_rho",
                "reversion_rate",
                "t_stat_hac",
                "hit_rate_rev_demeaned",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved figure: {fig_p.name}")


if __name__ == "__main__":
    main()
