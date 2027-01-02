"""TOPIXボラティリティ推定頻度間乖離：全11枚（本編10枚＋Appendix 1枚）16:9 PowerPoint体裁 HTML 生成スクリプト.

最終構成（主対象期間：直近1年間＝暦日365日［2026/1〜2026/12，242営業日］；長期推移は全期間）:
  Slide 1  : 表紙
  Slide 2  : サマリー（左：4行要約表，右：直近1年間の推定頻度別ボラティリティ棒3本）
  Slide 3  : 推定頻度別ボラティリティの推移と乖離（左：1年ローリング推移，右：直近1年間の推定頻度別ボラティリティ±1標準誤差）
  Slide 4  : 自己相関と推定頻度別ボラティリティの関係（解析解・単一図表）
  Slide 5  : 推定頻度別の自己相関（日次・週次・月次，単一3列図表・共通縦軸・±1標準誤差）
  Slide 6  : 要因分解：方向 × 時間帯（左右2パネル共通縦軸：下落後・上昇後 × 日中・夜間戻し幅±1標準誤差）
  Slide 7  : 投資主体別の需給動向：恒常的な売買水準（単一図表・直近52週・売買代金比）
  Slide 8  : 投資主体別の需給動向：当週の株価変動に対する反応（単一図表・直近52週・売買代金比）
  Slide 9  : 投資主体別の需給動向：前週の株価変動に対する反応（単一図表・直近52週・売買代金比）
  Slide 10 : リバーサル構造の整理・背景要因と今後の見通し（時間軸別・2行統合表）
  Slide 11 : Appendix：変動規模別のリバーサル検証（単一図表・大幅変動時 vs 通常時の戻し幅±1標準誤差）
"""

from __future__ import annotations

import base64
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
import matplotlib.dates as mdates
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from src.config import ANNUALIZATION_FACTOR, DATA_DIR, OUTPUT_DIR

SLIDE_FIG_DIR = OUTPUT_DIR / "figures_slides"
DECK_HTML_PATH = OUTPUT_DIR / "topix_volatility_deck.html"

# 配色パレット
C_NAVY = "#102a43"
C_DARK = "#243b53"
C_BLUE = "#1d4ed8"
C_TEAL = "#0f766e"
C_RED = "#b91c1c"
C_GRAY = "#64748b"


def _configure_plot_style() -> None:
    """16:9 スライド上で文字が明瞭に読める最小ノイズ設定."""
    plt.rcParams["font.family"] = ["Meiryo", "MS Gothic", "Yu Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 180
    plt.rcParams["font.size"] = 12.2
    plt.rcParams["axes.titlesize"] = 13.4
    plt.rcParams["axes.labelsize"] = 11.6
    plt.rcParams["xtick.labelsize"] = 10.6
    plt.rcParams["ytick.labelsize"] = 10.8
    plt.rcParams["legend.fontsize"] = 9.6
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["grid.color"] = "#94a3b8"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.edgecolor"] = "#9fb3c8"


def _save(fig: plt.Figure, fname: str) -> Path:
    SLIDE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = SLIDE_FIG_DIR / fname
    fig.savefig(path, bbox_inches="tight", facecolor="white", pad_inches=0.03)
    plt.close(fig)
    return path


def _to_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _ols_hac(y_v: np.ndarray, X_m: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """OLS係数および Newey-West (Bartlettカーネル) HAC標準誤差を算出する."""
    xtx_inv = np.linalg.pinv(X_m.T @ X_m)
    b_v = xtx_inv @ (X_m.T @ y_v)
    res = y_v - X_m @ b_v
    xu = X_m * res[:, None]
    S = xu.T @ xu
    L = min(max_lag, len(y_v) - 1)
    for lg in range(1, L + 1):
        wb = 1.0 - lg / (L + 1.0)
        g = xu[lg:].T @ xu[:-lg]
        S = S + wb * (g + g.T)
    se_v = np.sqrt(np.clip(np.diag(xtx_inv @ S @ xtx_inv), 0.0, None))
    return b_v, se_v


def _cond_reversion_rate(dy: np.ndarray, dx: np.ndarray, mask: np.ndarray, hac_lag: int) -> tuple[float, float]:
    """条件付き1%変動あたり戻し幅(%)およびHAC標準誤差を算出する."""
    b, se = _ols_hac(dy, np.where(mask, dx, 0.0).reshape(-1, 1), hac_lag)
    return -float(b[0]), float(se[0])


def _annotate_bars(
    ax: plt.Axes,
    xs: np.ndarray,
    vals: np.ndarray,
    errs: np.ndarray,
    color: str,
    span: float,
    fontsize: float = 9.8,
    fmt: str = "{:+.2f}%",
) -> None:
    """棒グラフ＋誤差棒の上端／下端にラベルを描画する."""
    for xv, vv, ev in zip(xs, vals, errs):
        if vv >= 0:
            ax.text(xv, vv + ev + span * 0.025, fmt.format(vv), ha="center", va="bottom", fontsize=fontsize, fontweight="bold", color=color)
        else:
            ax.text(xv, vv - ev - span * 0.025, fmt.format(vv), ha="center", va="top", fontsize=fontsize, fontweight="bold", color=color)


def generate_figures(panel_df: pd.DataFrame, inv_df: pd.DataFrame) -> tuple[dict[str, Path], dict[str, str]]:
    """全11枚構成に対応する図表10枚およびスライド本文用メトリクスを生成する."""
    _configure_plot_style()
    elig = panel_df.loc[panel_df["is_eligible_return"]].copy().reset_index(drop=True)
    paths: dict[str, Path] = {}
    TWO_COL = (5.75, 4.30)

    # 主対象期間：直近1年間（最終日から暦日365日以内＝2026/01/05〜2026/12/30，242営業日）
    end_dt = elig["Date"].iloc[-1]
    start_cutoff = end_dt - pd.Timedelta(days=365)
    sub_1y = elig.loc[elig["Date"] > start_cutoff].copy().reset_index(drop=True)
    d0, d1 = sub_1y["Date"].iloc[0], sub_1y["Date"].iloc[-1]
    e0, e1 = elig["Date"].iloc[0], elig["Date"].iloc[-1]
    period_short = f"{d0.year}/{d0.month}〜{d1.year}/{d1.month}"
    period_full = f"{d0.year}年{d0.month}月初〜{d1.month}月末" if d0.year == d1.year else f"{d0.year}年{d0.month}月初〜{d1.year}年{d1.month}月末"
    r_1y = sub_1y["log_ret_cc"]
    r_1y_arr = r_1y.to_numpy(dtype=float)
    r_on_1y = sub_1y["log_ret_on"].to_numpy(dtype=float)
    r_id_1y = sub_1y["log_ret_id"].to_numpy(dtype=float)
    T_1y = float(len(r_1y_arr))

    horizons = [1, 2, 3, 5, 10, 21]
    x_h = np.arange(len(horizons))
    v_1y = np.array(
        [float(r_1y.rolling(k).sum().dropna().std(ddof=1) * math.sqrt(ANNUALIZATION_FACTOR / k) * 100.0) for k in horizons],
        dtype=float,
    )
    n_eff_1y = np.array(
        [T_1y if k == 1 else (3.0 * k / (2.0 * k * k + 1.0)) * T_1y for k in horizons],
        dtype=float,
    )
    se_1y = v_1y / np.sqrt(2.0 * n_eff_1y)

    # ------------------------------------------------------------------
    # Slide 2 右図: 直近1年間の頻度別ボラティリティ（棒3本）
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=TWO_COL)
    s2_idx = [0, 3, 5]
    x_s2 = np.arange(3)
    v_s2, se_s2 = v_1y[s2_idx], se_1y[s2_idx]
    cols_s2 = [C_NAVY, C_BLUE, C_RED]
    ax.bar(x_s2, v_s2, width=0.50, yerr=se_s2, capsize=5.0, color=cols_s2, alpha=0.92, error_kw={"elinewidth": 1.45, "ecolor": C_DARK})
    for i, (vv, ss, cc) in enumerate(zip(v_s2, se_s2, cols_s2)):
        ax.text(i, vv + ss + 0.65, f"{vv:.1f}%", ha="center", va="bottom", fontsize=11.4, fontweight="bold", color=cc)
    ax.set_xticks(x_s2)
    ax.set_xticklabels(["日次\n（1日）", "週次\n（5日）", "月次\n（21日）"], fontsize=11.0)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 27.0)
    ax.set_ylabel("年率ボラティリティ（%，±1標準誤差）", fontsize=10.8)
    ax.set_title(f"推定頻度別ボラティリティ（{period_short}）", fontsize=12.4, fontweight="bold", pad=12)
    paths["s2_right"] = _save(fig, "n2_s2_right_summary.png")

    # ------------------------------------------------------------------
    # Slide 3: 左＝1年ローリング推移（暦日365日窓），右＝直近1年間の推定頻度別ボラティリティ
    # ------------------------------------------------------------------
    dates_all = elig["Date"].to_numpy()
    r_all = elig["log_ret_cc"].to_numpy(dtype=float)
    first_valid_dt = elig["Date"].iloc[0] + pd.Timedelta(days=365)
    vol_1d = np.full(len(elig), np.nan)
    vol_5d = np.full(len(elig), np.nan)
    vol_21d = np.full(len(elig), np.nan)
    csum_all = np.concatenate([[0.0], np.cumsum(r_all)])
    j_left = 0
    for i_idx in range(len(elig)):
        dt_i = elig["Date"].iloc[i_idx]
        if dt_i < first_valid_dt:
            continue
        cut_i = dt_i - pd.Timedelta(days=365)
        while j_left <= i_idx and elig["Date"].iloc[j_left] <= cut_i:
            j_left += 1
        seg = r_all[j_left : i_idx + 1]
        if len(seg) < 60:
            continue
        vol_1d[i_idx] = float(np.std(seg, ddof=1) * math.sqrt(ANNUALIZATION_FACTOR) * 100.0)
        seg5 = csum_all[j_left + 5 : i_idx + 2] - csum_all[j_left : i_idx + 2 - 5]
        seg21 = csum_all[j_left + 21 : i_idx + 2] - csum_all[j_left : i_idx + 2 - 21]
        vol_5d[i_idx] = float(np.std(seg5, ddof=1) * math.sqrt(ANNUALIZATION_FACTOR / 5.0) * 100.0)
        vol_21d[i_idx] = float(np.std(seg21, ddof=1) * math.sqrt(ANNUALIZATION_FACTOR / 21.0) * 100.0)

    valid_roll_dates = elig.loc[~np.isnan(vol_1d), "Date"]
    p0 = valid_roll_dates.iloc[0]
    long_period_full = f"{p0.year}/{p0.month}/{p0.day}〜{e1.year}/{e1.month}/{e1.day}"

    fig, ax = plt.subplots(figsize=TWO_COL)
    ax.plot(elig["Date"], vol_1d, color=C_NAVY, lw=1.7, label="日次（1日）")
    ax.plot(elig["Date"], vol_5d, color=C_BLUE, lw=1.5, label="週次（5日）")
    ax.plot(elig["Date"], vol_21d, color=C_RED, lw=1.5, label="月次（21日）")
    ax.axvline(pd.Timestamp("2024-08-05"), color=C_GRAY, ls=":", lw=1.0)
    ax.text(pd.Timestamp("2020-02-15"), 29.0, "2020年\n月次＞日次", fontsize=9.6, color=C_RED, fontweight="bold")
    ax.text(pd.Timestamp("2026-11-15"), 29.0, "2024/8〜\n日次＞月次", fontsize=9.6, color=C_NAVY, fontweight="bold", ha="right")
    ax.set_ylim(8, 33.5)
    ax.set_ylabel("年率ボラティリティ（直近1年・%）")
    ax.set_title("推定頻度別・1年ローリングボラティリティの推移", fontsize=12.4, fontweight="bold", pad=27)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, frameon=True, fontsize=9.6)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    paths["s3_left"] = _save(fig, "n2_s3_left_hist_freq.png")

    fig, ax = plt.subplots(figsize=TWO_COL)
    ax.errorbar(x_h, v_1y, yerr=se_1y, fmt="o-", ms=6.8, color=C_NAVY, lw=2.3, capsize=4.4, elinewidth=1.45, zorder=5)
    ax.text(0, v_1y[0] + se_1y[0] + 0.55, f"{v_1y[0]:.1f}%", ha="center", va="bottom", fontsize=10.2, color=C_NAVY, fontweight="bold")
    ax.text(3, v_1y[3] + se_1y[3] + 0.55, f"{v_1y[3]:.1f}%", ha="center", va="bottom", fontsize=10.0, color=C_NAVY, fontweight="bold")
    ax.text(5, v_1y[5] - se_1y[5] - 0.55, f"{v_1y[5]:.1f}%", ha="center", va="top", fontsize=10.2, color=C_NAVY, fontweight="bold")
    ax.set_xticks(x_h)
    ax.set_xticklabels(["1日", "2日", "3日", "5日\n（週次）", "10日", "21日\n（月次）"], fontsize=10.2)
    ax.set_xlim(-0.45, len(horizons) - 0.45)
    ax.set_ylim(9.5, 25.5)
    ax.set_ylabel("年率ボラティリティ（%，±1標準誤差）", fontsize=10.8)
    ax.set_title(f"推定頻度別ボラティリティ（{period_short}）", fontsize=12.4, fontweight="bold", pad=12)
    paths["s3_right"] = _save(fig, "n2_s3_right_vol_by_freq.png")

    # ------------------------------------------------------------------
    # Slide 4: ラグ1自己相関と推定頻度別ボラティリティの解析解（単一図表）
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.6, 4.45))
    sigma1 = 20.0
    k_arr = np.array(horizons, dtype=float)
    specs_s4 = [
        (+0.20, "正の自己相関（相関係数 +0.2）", C_BLUE, "s", "-"),
        (0.00, "自己相関なし（相関係数 0.0）", C_GRAY, "o", "--"),
        (-0.20, "負の自己相関（相関係数 -0.2）", C_RED, "^", "-"),
    ]
    for rho1, lbl, col, mk, ls in specs_s4:
        vol_k = sigma1 * np.sqrt(1.0 + 2.0 * (1.0 - 1.0 / k_arr) * rho1)
        ax.plot(x_h, vol_k, marker=mk, ms=7.6, color=col, ls=ls, lw=2.6, label=lbl)
        ax.text(x_h[-1] + 0.14, vol_k[-1], f"{vol_k[-1]:.1f}%", ha="left", va="center", fontsize=11.4, fontweight="bold", color=col)
    ax.text(x_h[0] - 0.14, sigma1, "20.0%", ha="right", va="center", fontsize=11.4, fontweight="bold", color=C_NAVY)
    ax.set_xticks(x_h)
    ax.set_xticklabels(["1日", "2日", "3日", "5日\n（週次）", "10日", "21日\n（月次）"], fontsize=11.4)
    ax.set_xlim(-0.75, len(horizons) - 0.25)
    ax.set_ylim(14.5, 25.0)
    ax.set_ylabel("年率ボラティリティ（%）", fontsize=12.0)
    ax.set_title("1営業日後の自己相関と推定頻度別ボラティリティの解析解（日次推定・年率20%基準）", fontsize=12.2, fontweight="bold", pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, frameon=True, fontsize=10.2, columnspacing=1.1)
    paths["s4_single"] = _save(fig, "n2_s4_single_analytical.png")

    # ------------------------------------------------------------------
    # Slide 5: 日次・週次・月次のラグ別自己相関（単一3列図表・共通縦軸）
    # ------------------------------------------------------------------
    dev_1y = r_1y_arr - np.mean(r_1y_arr)
    ss0_1y = float(np.sum(dev_1y * dev_1y))
    d_corrs, d_ses = [], []
    for m in range(1, 6):
        a, b = dev_1y[m:], dev_1y[:-m]
        d_corrs.append(float(np.sum(a * b) / ss0_1y))
        d_ses.append(math.sqrt(float(np.sum((a * a) * (b * b))) / (ss0_1y * ss0_1y)))

    def _block_ac_1y(k_blk: int, lags: list[int]) -> tuple[list[float], list[float]]:
        rk = pd.Series(r_1y_arr).rolling(k_blk).sum().dropna().to_numpy(dtype=float)
        rk_dev = rk - np.mean(rk)
        var_rk = float(np.mean(rk_dev * rk_dev))
        cs, ses = [], []
        for L in lags:
            step = k_blk * L
            a, b = rk_dev[step:], rk_dev[:-step]
            c_val = float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))
            z = a * b - np.mean(a * b)
            mz = len(z)
            s0 = float(np.sum(z * z))
            for lg in range(1, min(k_blk, mz - 1)):
                wb = 1.0 - lg / float(k_blk)
                s0 += 2.0 * wb * float(np.sum(z[lg:] * z[:-lg]))
            cs.append(c_val)
            ses.append((math.sqrt(max(s0, 0.0)) / mz) / var_rk)
        return cs, ses

    w_corrs, w_ses = _block_ac_1y(5, [1, 2, 3])
    m_corrs, m_ses = _block_ac_1y(21, [1, 2, 3])

    fig, axes_s5 = plt.subplots(1, 3, figsize=(10.6, 4.45), sharey=True, gridspec_kw={"width_ratios": [1.45, 1.0, 1.0], "wspace": 0.08})
    panel_specs_s5 = [
        (axes_s5[0], ["1日後", "2日後", "3日後", "4日後", "5日後"], d_corrs, d_ses, [C_RED, C_RED, C_GRAY, C_GRAY, C_GRAY], "日次リターン"),
        (axes_s5[1], ["1週後", "2週後", "3週後"], w_corrs, w_ses, [C_RED, C_GRAY, C_GRAY], "週次リターン（5日）"),
        (axes_s5[2], ["1ヶ月後", "2ヶ月後", "3ヶ月後"], m_corrs, m_ses, [C_GRAY, C_GRAY, C_GRAY], "月次リターン（21日）"),
    ]
    for idx_p, (ax_p, lbls_p, vals_p, ses_p, cols_p, title_p) in enumerate(panel_specs_s5):
        xp = np.arange(len(lbls_p))
        ax_p.bar(xp, vals_p, width=0.52, yerr=ses_p, capsize=4.2, color=cols_p, alpha=0.90, error_kw={"elinewidth": 1.35, "ecolor": C_NAVY})
        ax_p.axhline(0.0, color=C_NAVY, lw=1.0)
        for j, (vv, ss, cc) in enumerate(zip(vals_p, ses_p, cols_p)):
            txt_col = C_RED if cc == C_RED else C_DARK
            lbl_v = "0.00" if abs(vv) < 0.005 else f"{vv:+.2f}"
            if vv <= -0.005:
                ax_p.text(j, vv - ss - 0.020, lbl_v, ha="center", va="top", fontsize=9.8, fontweight="bold", color=txt_col)
            else:
                ax_p.text(j, vv + ss + 0.020, lbl_v, ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=txt_col)
        ax_p.set_xticks(xp)
        ax_p.set_xticklabels(lbls_p, fontsize=10.2)
        ax_p.set_xlim(-0.55, len(lbls_p) - 0.45)
        ax_p.set_title(title_p, fontsize=12.6, fontweight="bold", pad=10)
        if idx_p == 0:
            ax_p.set_ylabel("自己相関係数（±1標準誤差）", fontsize=11.4)
    axes_s5[0].set_ylim(-0.60, 0.40)
    paths["s5_single"] = _save(fig, "n2_s5_single_3freq_ac.png")

    # 共通：週次5営業日累積（全体・夜間・日中）
    r5_1y = pd.Series(r_1y_arr).rolling(5).sum().dropna().to_numpy(dtype=float)
    r5_on_1y = pd.Series(r_on_1y).rolling(5).sum().dropna().to_numpy(dtype=float)
    r5_id_1y = pd.Series(r_id_1y).rolling(5).sum().dropna().to_numpy(dtype=float)

    base_pairs = [
        ("日次\n（1営業日後）", r_1y_arr[:-1], r_1y_arr[1:], 0, 0.02),
        ("日次\n（2営業日後）", r_1y_arr[:-2], r_1y_arr[2:], 0, 0.02),
        ("週次\n（翌週）", r5_1y[:-5], r5_1y[5:], 4, 0.03),
    ]
    x3 = np.arange(3)
    w_single = 0.30

    # ------------------------------------------------------------------
    # Slide 6: 要因分解：方向 × 時間帯（左右2パネル共通縦軸：下落後／上昇後 × 日中／夜間）
    # ------------------------------------------------------------------
    time_pairs = [
        ("日次\n（1営業日後）", r_1y_arr[:-1], r_on_1y[1:], r_id_1y[1:], 0),
        ("日次\n（2営業日後）", r_1y_arr[:-2], r_on_1y[2:], r_id_1y[2:], 0),
        ("週次\n（翌週）", r5_1y[:-5], r5_on_1y[5:], r5_id_1y[5:], 4),
    ]
    dn_id_v, dn_id_se, dn_on_v, dn_on_se = [], [], [], []
    up_id_v, up_id_se, up_on_v, up_on_se = [], [], [], []

    for _, xcc, yon, yid, hlag in time_pairs:
        dx = xcc - np.mean(xcc)
        dy_id, dy_on = yid - np.mean(yid), yon - np.mean(yon)
        m_dn = xcc < 0.0
        for mask, id_v, id_se, on_v, on_se in [
            (m_dn, dn_id_v, dn_id_se, dn_on_v, dn_on_se),
            (~m_dn, up_id_v, up_id_se, up_on_v, up_on_se),
        ]:
            vi, sei = _cond_reversion_rate(dy_id, dx, mask, hlag)
            vo, seo = _cond_reversion_rate(dy_on, dx, mask, hlag)
            id_v.append(vi)
            id_se.append(sei)
            on_v.append(vo)
            on_se.append(seo)

    t_lbls = [p[0] for p in time_pairs]
    fig, axes_s6 = plt.subplots(1, 2, figsize=(11.2, 4.50), sharey=True, gridspec_kw={"wspace": 0.08})
    w_bar = 0.34
    dx_bar = 0.20
    dx_lbl = 0.22
    for idx_c, (ax_c, title_c, iv, ise, ov, ose) in enumerate([
        (axes_s6[0], "下落後", dn_id_v, dn_id_se, dn_on_v, dn_on_se),
        (axes_s6[1], "上昇後", up_id_v, up_id_se, up_on_v, up_on_se),
    ]):
        ax_c.bar(x3 - dx_bar, iv, width=w_bar, yerr=ise, capsize=4.0, color=C_RED, alpha=0.90, error_kw={"elinewidth": 1.35, "ecolor": C_NAVY}, label="日中")
        ax_c.bar(x3 + dx_bar, ov, width=w_bar, yerr=ose, capsize=4.0, color=C_BLUE, alpha=0.88, error_kw={"elinewidth": 1.35, "ecolor": C_NAVY}, label="夜間")
        _annotate_bars(ax_c, x3 - dx_lbl, np.array(iv), np.array(ise), C_RED, 0.44, fontsize=9.0)
        _annotate_bars(ax_c, x3 + dx_lbl, np.array(ov), np.array(ose), C_BLUE, 0.44, fontsize=9.0)
        ax_c.axhline(0.0, color=C_NAVY, lw=1.0)
        ax_c.set_xticks(x3)
        ax_c.set_xticklabels(t_lbls, fontsize=10.6)
        ax_c.set_xlim(-0.62, 2.62)
        ax_c.set_title(title_c, fontsize=12.8, fontweight="bold", pad=8)
        if idx_c == 0:
            ax_c.set_ylabel("1%変動あたりの戻し幅（%，±1標準誤差）", fontsize=11.0)
    axes_s6[0].set_ylim(-0.06, 0.38)
    axes_s6[0].set_yticks([-0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35])
    axes_s6[0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    handles_s6, labels_s6 = axes_s6[0].get_legend_handles_labels()
    fig.legend(handles_s6, labels_s6, loc="upper center", bbox_to_anchor=(0.52, 1.04), ncol=2, frameon=True, fontsize=10.6, columnspacing=1.8)
    paths["s6_single_dir_time"] = _save(fig, "n2_s6_single_dir_time.png")

    # ------------------------------------------------------------------
    # Slide 7〜9: 投資主体別の需給動向（直近52週・売買代金比，単一図表・全8区分）
    # f_{i,s} = a + b_same * r_s + b_prev * r_{s-1} + u_s
    # ------------------------------------------------------------------
    inv_elig = inv_df.loc[inv_df["is_eligible_week"]].copy().sort_values("DateTo").reset_index(drop=True)
    inv_elig["r_prev_pct"] = inv_elig["r_cc_pct"].shift(1)
    inv_elig = inv_elig.dropna(subset=["r_prev_pct"]).reset_index(drop=True)

    inv_specs = [
        ("Foreigners_net_ratio", "海外投資家", C_BLUE, 1.85, "-"),
        ("Individuals_net_ratio", "個人", C_RED, 1.85, "-"),
        ("Proprietary_net_ratio", "自己", C_NAVY, 1.85, "-"),
        ("TrustBanks_net_ratio", "信託銀行", C_TEAL, 1.85, "-"),
        ("BusinessCos_net_ratio", "事業法人", "#d97706", 1.85, "-"),
        ("InvestmentTrusts_net_ratio", "投資信託", "#7c3aed", 1.40, "-"),
        ("InsuranceCos_net_ratio", "生損保", "#be185d", 1.35, "--"),
        ("Others_net_ratio", "その他", "#94a3b8", 1.25, "-."),
    ]
    W_INV = 52
    roll_dates: list[pd.Timestamp] = []
    roll_const: dict[str, list[float]] = {c: [] for c, *_ in inv_specs}
    roll_same: dict[str, list[float]] = {c: [] for c, *_ in inv_specs}
    roll_prev: dict[str, list[float]] = {c: [] for c, *_ in inv_specs}
    for i_w in range(W_INV, len(inv_elig) + 1):
        seg_w = inv_elig.iloc[i_w - W_INV : i_w]
        X_w = np.column_stack([np.ones(W_INV), seg_w["r_cc_pct"].to_numpy(dtype=float), seg_w["r_prev_pct"].to_numpy(dtype=float)])
        xtx_w = np.linalg.pinv(X_w.T @ X_w) @ X_w.T
        roll_dates.append(seg_w["DateTo"].iloc[-1])
        for col_w, *_ in inv_specs:
            bw = xtx_w @ seg_w[col_w].to_numpy(dtype=float)
            roll_const[col_w].append(float(bw[0]))
            roll_same[col_w].append(float(bw[1]))
            roll_prev[col_w].append(float(bw[2]))

    inv_p0, inv_p1 = roll_dates[0], roll_dates[-1]
    inv_period_full = f"{inv_p0.year}/{inv_p0.month}/{inv_p0.day}〜{inv_p1.year}/{inv_p1.month}/{inv_p1.day}"

    def _plot_inv_rolling(
        series_map: dict[str, list[float]],
        ylabel: str,
        title: str,
        ylim: tuple[float, float],
        yticks: list[float],
        fname: str,
    ) -> Path:
        fig, ax = plt.subplots(figsize=(10.5, 4.42))
        for col_w, jp_lbl, col_hex, lw_v, ls_v in inv_specs:
            ax.plot(roll_dates, series_map[col_w], color=col_hex, lw=lw_v, ls=ls_v, label=jp_lbl, alpha=0.92)
        ax.axhline(0.0, color=C_NAVY, lw=1.0, zorder=2)
        ax.axvline(pd.Timestamp("2024-08-05"), color=C_GRAY, ls=":", lw=1.1)
        ax.text(pd.Timestamp("2024-09-15"), ylim[1] - (ylim[1] - ylim[0]) * 0.08, "2024/8", fontsize=9.6, color=C_DARK, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_ylabel(ylabel, fontsize=11.0)
        ax.set_title(title, fontsize=13.0, fontweight="bold", pad=48)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True, fontsize=9.8, columnspacing=1.3, handlelength=2.2)
        return _save(fig, fname)

    paths["s7_inv_const"] = _plot_inv_rolling(
        roll_const,
        "恒常的な買越比率（売買代金比・%）",
        "株価変動を除いた恒常的な買越比率の推移（直近52週・売買代金比）",
        (-1.15, 1.25),
        [-1.0, -0.5, 0.0, 0.5, 1.0],
        "n2_s7_inv_const.png",
    )
    paths["s8_inv_same"] = _plot_inv_rolling(
        roll_same,
        "1%上昇あたりの買越比率変化（%）",
        "当週のTOPIX 1%上昇に対する買越比率の変化（直近52週・売買代金比）",
        (-1.20, 1.05),
        [-1.0, -0.5, 0.0, 0.5, 1.0],
        "n2_s8_inv_same.png",
    )
    paths["s9_inv_prev"] = _plot_inv_rolling(
        roll_prev,
        "1%上昇あたりの買越比率変化（%）",
        "前週のTOPIX 1%上昇に対する翌週の買越比率の変化（直近52週・売買代金比）",
        (-0.45, 0.62),
        [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6],
        "n2_s9_inv_prev.png",
    )

    # ------------------------------------------------------------------
    # Slide 11 (Appendix): 変動規模（大幅変動時 vs 通常時）
    # ------------------------------------------------------------------
    m_ext_v, m_ext_se, m_nrm_v, m_nrm_se = [], [], [], []
    ext_pcts: list[float] = []
    for _, xv, yv, hlag, thr_m in base_pairs:
        dx, dy = xv - np.mean(xv), yv - np.mean(yv)
        m_ext = np.abs(xv) >= thr_m
        ext_pcts.append(float(np.mean(m_ext) * 100.0))
        rv_e, se_e = _cond_reversion_rate(dy, dx, m_ext, hlag)
        rv_n, se_n = _cond_reversion_rate(dy, dx, ~m_ext, hlag)
        m_ext_v.append(rv_e)
        m_ext_se.append(se_e)
        m_nrm_v.append(rv_n)
        m_nrm_se.append(se_n)

    fig, ax = plt.subplots(figsize=(9.6, 4.45))
    ax.bar(x3 - w_single / 2, m_ext_v, width=w_single, yerr=m_ext_se, capsize=4.6, color=C_NAVY, alpha=0.90, error_kw={"elinewidth": 1.4, "ecolor": C_NAVY}, label="大幅変動時（日次2%以上・週次3%以上）")
    ax.bar(x3 + w_single / 2, m_nrm_v, width=w_single, yerr=m_nrm_se, capsize=4.6, color=C_TEAL, alpha=0.88, error_kw={"elinewidth": 1.4, "ecolor": C_NAVY}, label="通常時（日次2%未満・週次3%未満）")
    ax.axhline(0.0, color=C_NAVY, lw=1.0)
    _annotate_bars(ax, x3 - w_single / 2, np.array(m_ext_v), np.array(m_ext_se), C_NAVY, 0.62, fontsize=10.6)
    _annotate_bars(ax, x3 + w_single / 2, np.array(m_nrm_v), np.array(m_nrm_se), C_TEAL, 0.62, fontsize=10.6)
    ax.set_xticks(x3)
    ax.set_xticklabels([p[0] for p in base_pairs], fontsize=11.4)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.06, 0.56)
    ax.set_yticks([0.00, 0.10, 0.20, 0.30, 0.40, 0.50])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_ylabel("1%変動あたりの戻し幅（%，±1標準誤差）", fontsize=11.0)
    ax.set_title(f"変動規模別の1%変動あたり戻し幅（{period_short}）", fontsize=13.6, fontweight="bold", pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=True, fontsize=10.0, columnspacing=1.2)
    paths["s8_appendix_mag"] = _save(fig, "n2_s7_single_mag_rev.png")

    metrics = {
        "period_short": period_short,
        "period_full": period_full,
        "long_period_full": long_period_full,
        "inv_period_full": inv_period_full,
        "n_1y": str(len(sub_1y)),
        "vol_1d": f"{v_1y[0]:.1f}%",
        "vol_5d": f"{v_1y[3]:.1f}%",
        "vol_21d": f"{v_1y[5]:.1f}%",
        "d1_ext_pct": f"{ext_pcts[0]:.0f}%",
        "w1_ext_pct": f"{ext_pcts[2]:.0f}%",
    }
    return paths, metrics


def _build_deck_html(uris: dict[str, str], m: dict[str, str]) -> str:
    """全11枚 16:9 PowerPoint体裁 HTML を組み立てる（最小情報量・完全整合版）."""
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TOPIXボラティリティの推定頻度間乖離</title>
<style>
  :root {{
    --navy: #102a43;
    --dark: #243b53;
    --blue: #1d4ed8;
    --red: #b91c1c;
    --teal: #0f766e;
    --ink: #1e293b;
    --muted: #475569;
    --line: #cbd5e1;
    --desk: #dde3ea;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Meiryo", "メイリオ", "Hiragino Kaku Gothic ProN", "Yu Gothic", sans-serif;
    background: var(--desk);
    color: var(--ink);
    padding: 44px 10px 24px;
  }}

  .toolbar {{
    position: fixed;
    top: 0; left: 0; right: 0;
    height: 36px;
    background: var(--navy);
    color: #fff;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 14px;
    z-index: 100;
    font-size: 12px;
    box-shadow: 0 2px 8px rgba(16,42,67,0.22);
  }}
  .toolbar-left {{ font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .toolbar-right {{ display: flex; align-items: center; gap: 6px; flex-shrink: 0; }}
  .tb-btn {{
    background: rgba(255,255,255,0.14);
    color: #fff;
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 3px;
    padding: 3px 9px;
    font-size: 11px;
    cursor: pointer;
  }}
  .tb-btn:hover, .tb-btn.active {{ background: #fff; color: var(--navy); font-weight: 700; }}
  .tb-page {{ font-variant-numeric: tabular-nums; font-size: 11.5px; min-width: 44px; text-align: center; }}

  .deck {{ display: flex; flex-direction: column; align-items: center; gap: 14px; }}
  body.present-mode {{ padding: 38px 6px 6px; overflow: hidden; }}
  body.present-mode .deck {{ height: calc(100vh - 44px); justify-content: center; }}
  body.present-mode .slide-frame {{ display: none; }}
  body.present-mode .slide-frame.current {{
    display: block;
    max-width: min(1440px, calc((100vh - 48px) * 16 / 9));
  }}

  .slide-frame {{
    width: 100%;
    max-width: 1360px;
    aspect-ratio: 16 / 9;
    background: #fff;
    box-shadow: 0 6px 20px rgba(16, 42, 67, 0.16);
    border: 1px solid #cbd5e1;
    overflow: hidden;
    position: relative;
  }}
  .slide {{
    width: 100%;
    height: 100%;
    padding: 1.1% 1.6% 0.9%;
    display: grid;
    grid-template-rows: auto auto 1fr auto;
    gap: 0.7%;
  }}

  /* 表紙 */
  .slide.cover {{
    grid-template-rows: 1fr;
    background: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
    border-left: 12px solid var(--navy);
    padding: 4.2% 5.0%;
  }}
  .cover-main {{ display: flex; flex-direction: column; justify-content: center; gap: 22px; }}
  .cover-title {{
    font-size: clamp(28px, 3.3vw, 44px);
    font-weight: 700;
    color: var(--navy);
    line-height: 1.3;
    letter-spacing: -0.01em;
  }}
  .cover-sub {{
    font-size: clamp(16px, 1.65vw, 22px);
    color: var(--dark);
    font-weight: 600;
    border-bottom: 2.5px solid var(--navy);
    padding-bottom: 14px;
  }}
  .cover-agenda {{
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 12px;
    font-size: clamp(14.5px, 1.38vw, 18.5px);
    color: var(--ink);
  }}
  .cover-agenda li {{ padding-left: 14px; border-left: 4px solid var(--blue); line-height: 1.4; }}
  .cover-agenda li.agenda-app {{ border-left-color: #94a3b8; color: var(--muted); }}

  .slide-title-bar {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    border-bottom: 2px solid var(--navy);
    padding-bottom: 0.3%;
    gap: 10px;
  }}
  .slide-title {{ font-size: clamp(18px, 1.85vw, 24px); font-weight: 700; color: var(--navy); line-height: 1.25; }}

  .slide-message {{
    background: #f1f5f9;
    border-left: 4px solid var(--blue);
    padding: 0.55% 1.1%;
    font-size: clamp(15px, 1.48vw, 19.5px);
    font-weight: 700;
    color: var(--navy);
    line-height: 1.38;
  }}

  .slide-body {{ min-height: 0; display: grid; gap: 1.0%; align-items: stretch; }}
  .slide-body.two-col {{ grid-template-columns: 1fr 1fr; }}

  .panel {{
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #fff;
    overflow: hidden;
  }}
  .panel img {{ width: 100%; height: 100%; object-fit: contain; display: block; cursor: zoom-in; }}

  .slide-footnote {{
    border-top: 1px solid #e2e8f0;
    padding-top: 0.35%;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
    font-size: clamp(10.5px, 0.94vw, 12.2px);
    color: var(--muted);
    line-height: 1.42;
  }}
  .slide-footnote.no-note {{ border-top: none; padding-top: 0; }}
  .slide-footnote .fn-text {{ flex: 1; }}
  .slide-num {{
    font-size: clamp(11px, 1.0vw, 13.5px);
    font-weight: 700;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    flex-shrink: 0;
    white-space: nowrap;
  }}

  .matrix-card {{
    min-height: 0;
    display: flex;
    flex-direction: column;
    border: 1px solid var(--line);
    background: #fff;
    overflow: hidden;
  }}
  .matrix-head {{
    background: var(--navy);
    color: #fff;
    padding: 0.8% 1.4%;
    font-size: clamp(14px, 1.38vw, 18px);
    font-weight: 700;
    flex-shrink: 0;
  }}
  .matrix-head.alt {{ background: var(--dark); }}
  .matrix-table {{
    width: 100%;
    height: 100%;
    table-layout: fixed;
    border-collapse: collapse;
    font-size: clamp(13.5px, 1.30vw, 17px);
    line-height: 1.48;
  }}
  .matrix-table th, .matrix-table td {{
    border-bottom: 1px solid #e2e8f0;
    padding: 0.85% 1.25%;
    text-align: left;
    vertical-align: middle;
    word-break: break-word;
  }}
  .matrix-table thead tr {{ height: 44px; }}
  .matrix-table thead th {{
    background: #f1f5f9;
    color: var(--navy);
    font-weight: 700;
    border-bottom: 2px solid var(--navy);
    padding: 0.75% 1.2%;
  }}
  .matrix-table tbody th {{ background: #f8fafc; color: var(--navy); font-weight: 700; }}
  .matrix-table tbody tr:nth-child(even) td {{ background: #fafcff; }}
  .matrix-table tr:last-child th, .matrix-table tr:last-child td {{ border-bottom: none; }}

  .badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 2px;
    font-size: clamp(11px, 1.0vw, 13px);
    font-weight: 700;
    margin: 2px 4px 2px 0;
    white-space: nowrap;
  }}
  .b-day {{ background: #fee2e2; color: #991b1b; }}
  .b-wk {{ background: #ccfbf1; color: #115e59; }}
  .b-struct {{ background: #dbeafe; color: #1e40af; }}
  .b-env {{ background: #fef3c7; color: #92400e; }}
  .factor-list {{ display: flex; flex-direction: column; gap: 8px; }}
  .factor-item {{ display: flex; align-items: baseline; gap: 8px; }}
  .factor-item .badge {{ margin: 0; flex-shrink: 0; min-width: 64px; text-align: center; }}

  .lightbox {{
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(16, 42, 67, 0.92);
    z-index: 200;
    padding: 12px;
    flex-direction: column;
    justify-content: center;
    align-items: center;
  }}
  .lightbox.open {{ display: flex; }}
  .lightbox img {{ max-width: 96vw; max-height: 88vh; background: #fff; border-radius: 3px; }}
  .lightbox-close {{
    margin-top: 10px;
    background: #fff;
    color: var(--navy);
    border: none;
    border-radius: 3px;
    padding: 5px 16px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
  }}

  @page {{ size: 13.333in 7.5in; margin: 0; }}
  @media print {{
    body {{ background: #fff; padding: 0; overflow: visible !important; }}
    .toolbar, .lightbox {{ display: none !important; }}
    .deck {{ display: block !important; height: auto !important; }}
    .slide-frame {{
      display: block !important;
      width: 13.333in !important;
      height: 7.5in !important;
      max-width: none !important;
      box-shadow: none !important;
      border: none !important;
      break-after: page;
      page-break-after: always;
    }}
    .slide-frame:last-child {{ break-after: auto; page-break-after: auto; }}
  }}
</style>
</head>
<body>

<header class="toolbar">
  <div class="toolbar-left">TOPIXボラティリティの推定頻度間乖離</div>
  <div class="toolbar-right">
    <button class="tb-btn" id="modeBtn">スライド送り</button>
    <button class="tb-btn" id="prevBtn">◀</button>
    <span class="tb-page" id="pageIndicator">1 / 11</span>
    <button class="tb-btn" id="nextBtn">▶</button>
    <button class="tb-btn" id="printBtn">PDF出力</button>
  </div>
</header>

<main class="deck" id="deck">

  <!-- Slide 1: 表紙 -->
  <div class="slide-frame current" data-idx="1">
    <section class="slide cover">
      <div class="cover-main">
        <h1 class="cover-title">TOPIXボラティリティの推定頻度間乖離</h1>
        <div class="cover-sub">日次・週次リバーサルの構造分析と今後の見通し</div>
        <ul class="cover-agenda">
          <li>1. 推定頻度別ボラティリティの推移と自己相関の関係（Slide 3〜4）</li>
          <li>2. 推定頻度別の自己相関（Slide 5）</li>
          <li>3. 要因分解：方向 × 時間帯（Slide 6）</li>
          <li>4. 投資主体別の需給動向（Slide 7〜9）</li>
          <li>5. リバーサル構造の整理・背景要因と今後の見通し（Slide 10）</li>
          <li class="agenda-app">Appendix. 変動規模別のリバーサル検証（Slide 11）</li>
        </ul>
      </div>
    </section>
  </div>

  <!-- Slide 2: サマリー -->
  <div class="slide-frame" data-idx="2">
    <section class="slide">
      <div class="slide-title-bar">
        <div class="slide-title">サマリー</div>
      </div>
      <div class="slide-message">
        直近1年間（{m['period_short']}）の推定頻度間ボラティリティ乖離（日次{m['vol_1d']}・月次{m['vol_21d']}）は，1〜2営業日後および翌週に生じるリバーサルが主因であり，特に翌週の日中市場での反転が大きく寄与している．
      </div>
      <div class="slide-body two-col">
        <div class="matrix-card">
          <div class="matrix-head">要点</div>
          <table class="matrix-table">
            <colgroup>
              <col style="width:28%;">
              <col style="width:72%;">
            </colgroup>
            <tr>
              <th>推定頻度間の乖離<br>（Slide 3〜4）</th>
              <td>日次{m['vol_1d']}・週次{m['vol_5d']}・月次{m['vol_21d']}と推定頻度による差が大きく，2024/8以降継続．</td>
            </tr>
            <tr>
              <th>発生タイミング<br>（Slide 5）</th>
              <td>負の自己相関は日次（1〜2営業日後）と週次（翌週）に確認（月次は標本数が少なく推定誤差が大きいため有意な相関は確認されない）．</td>
            </tr>
            <tr>
              <th>方向・時間帯<br>（Slide 6）</th>
              <td>日次（1営業日後）は下落後の夜間での戻りが中心である一方，週次（翌週）は下落後・上昇後の双方で日中市場での戻りが大きい．</td>
            </tr>
            <tr>
              <th>投資主体別の需給<br>（Slide 7〜9）</th>
              <td>2024/8以降は自己の前週変動に対する順張り反応が大きく低下する一方，信託銀行の逆張り反応が継続．</td>
            </tr>
          </table>
        </div>
        <div class="panel"><img src="{uris['s2_right']}" alt="直近1年間の推定頻度別ボラティリティ"></div>
      </div>
      <footer class="slide-footnote">
        <div class="fn-text">対象期間：{m['period_full']}（{m['n_1y']}営業日）．右図は，各営業日から起算した1日・5営業日（週次）・21営業日（月次）の対数収益率（リターン）から算出した年率ボラティリティ（年252営業日換算）と±1標準誤差（エラーバー）を示す．</div>
        <div class="slide-num">2 / 11</div>
      </footer>
    </section>
  </div>

  <!-- Slide 3: 推定頻度別ボラティリティの推移と乖離 -->
  <div class="slide-frame" data-idx="3">
    <section class="slide">
      <div class="slide-title-bar">
        <div class="slide-title">推定頻度別ボラティリティの推移と乖離</div>
      </div>
      <div class="slide-message">
        直近1年間（{m['period_short']}）の年率ボラティリティは日次{m['vol_1d']}に対し月次（21営業日）{m['vol_21d']}と推定頻度による差が大きく，2024/8以降この乖離が継続している．
      </div>
      <div class="slide-body two-col">
        <div class="panel"><img src="{uris['s3_left']}" alt="推定頻度別・1年ローリングボラティリティの推移"></div>
        <div class="panel"><img src="{uris['s3_right']}" alt="直近1年間（{m['period_short']}）の推定頻度別ボラティリティ"></div>
      </div>
      <footer class="slide-footnote">
        <div class="fn-text">対象期間：左図は{m['long_period_full']}，右図は{m['period_full']}（{m['n_1y']}営業日）．左図は各営業日時点の直近1年間における推定頻度別の年率ボラティリティ推移．右図のエラーバーは計測期間の重複を考慮した±1標準誤差の近似値を示す．</div>
        <div class="slide-num">3 / 11</div>
      </footer>
    </section>
  </div>

  <!-- Slide 4: 自己相関と推定頻度別ボラティリティの関係（解析解） -->
  <div class="slide-frame" data-idx="4">
    <section class="slide">
      <div class="slide-title-bar">
        <div class="slide-title">自己相関と推定頻度別ボラティリティの関係（解析解）</div>
      </div>
      <div class="slide-message">
        日次リターンに負の自己相関（リバーサル）があると低頻度ほど年率ボラティリティは小さく推定されるため，以下では日次・週次・月次の各頻度で負の自己相関が生じているかを検証する．
      </div>
      <div class="slide-body">
        <div class="panel"><img src="{uris['s4_single']}" alt="1営業日後の自己相関と推定頻度別ボラティリティの解析解"></div>
      </div>
      <footer class="slide-footnote">
        <div class="fn-text">日次リターンから推定した年率ボラティリティを20%とし，1営業日後のリターンとの自己相関係数（ρ）のみが存在（2営業日後以降の自己相関は0）すると仮定した解析解．N営業日集計の年率ボラティリティは 20% × √[1 + 2(1 − 1/N)ρ] で算出．</div>
        <div class="slide-num">4 / 11</div>
      </footer>
    </section>
  </div>

  <!-- Slide 5: 推定頻度別の自己相関（日次・週次・月次） -->
  <div class="slide-frame" data-idx="5">
    <section class="slide">
      <div class="slide-title-bar">
        <div class="slide-title">推定頻度別の自己相関（日次・週次・月次）</div>
      </div>
      <div class="slide-message">
        直近1年間（{m['period_short']}）では，日次（1〜2営業日後）と特に週次（1週後）に負の自己相関が確認される一方，月次は標本数が少なく推定誤差が大きいため，有意な負の自己相関は確認されない．
      </div>
      <div class="slide-body">
        <div class="panel"><img src="{uris['s5_single']}" alt="推定頻度別の自己相関（{m['period_short']}）"></div>
      </div>
      <footer class="slide-footnote">
        <div class="fn-text">対象期間：{m['period_full']}（{m['n_1y']}営業日）．赤色は以降の要因分解で対象とする日次・週次を強調表示．エラーバーは±1標準誤差であり，5%水準で統計的に有意なのは日次2日後と週次1週後（月次1ヶ月後は標本数が少なく推定誤差が大きいため非有意）．週次・月次は毎日起算日をずらして算出しており，隣接1営業日の影響を除いても週次1週後は有意．</div>
        <div class="slide-num">5 / 11</div>
      </footer>
    </section>
  </div>

  <!-- Slide 6: 要因分解：方向 × 時間帯 -->
  <div class="slide-frame" data-idx="6">
    <section class="slide">
      <div class="slide-title-bar">
        <div class="slide-title">要因分解：方向 × 時間帯</div>
      </div>
      <div class="slide-message">
        直近1年間（{m['period_short']}）では，日次（1〜2営業日後）は下落後の夜間を中心に日中・夜間で分散して戻る一方，週次（翌週）は下落後・上昇後の双方で日中市場での戻し幅が大きい．
      </div>
      <div class="slide-body">
        <div class="panel"><img src="{uris['s6_single_dir_time']}" alt="方向×時間帯別の1%変動あたり戻し幅（{m['period_short']}）"></div>
      </div>
      <footer class="slide-footnote">
        <div class="fn-text">対象期間：{m['period_full']}（{m['n_1y']}営業日）．日中は始値から終値，夜間は前日終値から当日始値（週次は各5営業日分合計），リターン0未満を下落・0以上を上昇に分類．1%変動に対し1〜2営業日後・翌週の日中・夜間で何%戻るか（戻し幅，エラーバーは±1標準誤差）を示す．5%水準で有意なのは日次1営業日後の「下落後・夜間」と週次翌週の「下落後・日中」「上昇後・日中」．</div>
        <div class="slide-num">6 / 11</div>
      </footer>
    </section>
  </div>

  <!-- Slide 7: 投資主体別の需給動向：恒常的な売買水準 -->
  <div class="slide-frame" data-idx="7">
    <section class="slide">
      <div class="slide-title-bar">
        <div class="slide-title">投資主体別の需給動向：恒常的な売買水準</div>
      </div>
      <div class="slide-message">
        株価変動を除いた恒常的な売買水準では，事業法人の継続的な買い越しが市場を下支えする一方，信託銀行は2023年以降おおむね売り越し基調で推移している．
      </div>
      <div class="slide-body">
        <div class="panel"><img src="{uris['s7_inv_const']}" alt="株価変動を除いた恒常的な買越比率の推移（直近52週・売買代金比）"></div>
      </div>
      <footer class="slide-footnote">
        <div class="fn-text">対象期間：{m['inv_period_full']}（東証一部・プライム市場の投資部門別売買動向，直近52週で算出）．各主体の週次買越比率（片道売買代金に対する比率）から当週および前週のTOPIX変動への反応を除いた水準を示す．自己は証券会社の自己勘定売買（先物裁定・ETF設定解約・ヘッジ等），その他は都銀・地銀等，証券会社，その他法人，その他金融機関の合算．</div>
        <div class="slide-num">7 / 11</div>
      </footer>
    </section>
  </div>

  <!-- Slide 8: 投資主体別の需給動向：当週の株価変動に対する反応 -->
  <div class="slide-frame" data-idx="8">
    <section class="slide">
      <div class="slide-title-bar">
        <div class="slide-title">投資主体別の需給動向：当週の株価変動に対する反応</div>
      </div>
      <div class="slide-message">
        当週の株価変動に対しては，全期間を通じて個人が逆張り，海外投資家と自己が順張りで反応する構造が続いており，国内機関・法人の反応は小さい．
      </div>
      <div class="slide-body">
        <div class="panel"><img src="{uris['s8_inv_same']}" alt="当週のTOPIX 1%上昇に対する買越比率の変化（直近52週・売買代金比）"></div>
      </div>
      <footer class="slide-footnote">
        <div class="fn-text">対象期間：{m['inv_period_full']}（直近52週で算出）．当週のTOPIXが1%上昇した際に，各投資主体の買越比率（片道売買代金比）が何%変化するかを示す（正の値が順張り，負の値が逆張り）．前週の株価変動の影響を除いて算出．</div>
        <div class="slide-num">8 / 11</div>
      </footer>
    </section>
  </div>

  <!-- Slide 9: 投資主体別の需給動向：前週の株価変動に対する反応 -->
  <div class="slide-frame" data-idx="9">
    <section class="slide">
      <div class="slide-title-bar">
        <div class="slide-title">投資主体別の需給動向：前週の株価変動に対する反応</div>
      </div>
      <div class="slide-message">
        前週の株価変動に対しては，2024/8以降に自己の順張り反応が大きく低下する一方，信託銀行は継続的に逆張りで反応している．
      </div>
      <div class="slide-body">
        <div class="panel"><img src="{uris['s9_inv_prev']}" alt="前週のTOPIX 1%上昇に対する翌週の買越比率の変化（直近52週・売買代金比）"></div>
      </div>
      <footer class="slide-footnote">
        <div class="fn-text">対象期間：{m['inv_period_full']}（直近52週で算出）．前週のTOPIXが1%上昇した際に，翌週の各投資主体の買越比率（片道売買代金比）が何%変化するかを示す（正の値が順張り，負の値が逆張り）．当週の株価変動の影響を除いて算出．</div>
        <div class="slide-num">9 / 11</div>
      </footer>
    </section>
  </div>

  <!-- Slide 10: リバーサル構造の整理・背景要因と今後の見通し -->
  <div class="slide-frame" data-idx="10">
    <section class="slide">
      <div class="slide-title-bar">
        <div class="slide-title">リバーサル構造の整理・背景要因と今後の見通し</div>
      </div>
      <div class="slide-message">
        日次は下落後の翌朝修正を中心とした短期調整，週次は翌週の日中市場を中心に下落・上昇の双方で戻るリバーサルであり，信託銀行等の逆張り需給が機能し自己等の順張り追随が抑えられる相場環境が続く限り，推定頻度間の乖離は継続する可能性がある．
      </div>
      <div class="slide-body">
        <div class="matrix-card">
          <table class="matrix-table">
            <colgroup>
              <col style="width:15%;">
              <col style="width:39%;">
              <col style="width:46%;">
            </colgroup>
            <thead>
              <tr>
                <th>時間軸</th>
                <th>確認された傾向（Slide 6〜9）</th>
                <th>考えられる背景要因（仮説）</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th><span class="badge b-day">日次</span><br>1〜2営業日後</th>
                <td>・1営業日後は下落後の夜間での戻りが中心（上昇後は小さい）<br>・2営業日後は日中・夜間に分散して戻る<br>・当週の株価変動に対しては個人の逆張りが一貫して大きい</td>
                <td>
                  <div class="factor-list">
                    <div class="factor-item"><span class="badge b-struct">構造的</span><span>下落時の個人の押し目買い（短期の値動き吸収）</span></div>
                    <div class="factor-item"><span class="badge b-env">環境依存</span><span>海外市場（米国株・為替）を受けた翌朝の修正</span></div>
                    <div class="factor-item"><span class="badge b-env">環境依存</span><span>政策ヘッドラインへの反応と短期修正</span></div>
                  </div>
                </td>
              </tr>
              <tr>
                <th><span class="badge b-wk">週次</span><br>翌週</th>
                <td>・下落後・上昇後の双方とも，翌週の日中市場での戻りが夜間を大きく上回る<br>・前週変動に対し信託銀行は継続的に逆張り反応する一方，2024/8以降は自己の順張り反応が大きく低下<br>・事業法人の株価反応は小さく，個人も2024/8以降は前週変動への反応が消失</td>
                <td>
                  <div class="factor-list">
                    <div class="factor-item"><span class="badge b-struct">構造的</span><span>年金基金・機関投資家（信託銀行等）の資産配分リバランス</span></div>
                    <div class="factor-item"><span class="badge b-env">環境依存</span><span>証券自己（先物裁定・ヘッジ等）の順張り追随の弱まりと週単位の振れ</span></div>
                    <div class="factor-item"><span class="badge b-env">環境依存</span><span>先物市場等における短期ポジションの週次調整</span></div>
                  </div>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      <footer class="slide-footnote no-note">
        <div class="fn-text"></div>
        <div class="slide-num">10 / 11</div>
      </footer>
    </section>
  </div>

  <!-- Slide 11: Appendix（変動規模別のリバーサル検証） -->
  <div class="slide-frame" data-idx="11">
    <section class="slide">
      <div class="slide-title-bar">
        <div class="slide-title">Appendix：変動規模別のリバーサル検証（大幅変動時・通常時）</div>
      </div>
      <div class="slide-message">
        直近1年間（{m['period_short']}）の戻し幅は日次・週次とも大幅変動時と通常時で大きな差は見られず，リバーサルは大幅変動時に限らず通常時でも生じている．
      </div>
      <div class="slide-body">
        <div class="panel"><img src="{uris['s8_appendix_mag']}" alt="変動規模別の1%変動あたり戻し幅（{m['period_short']}）"></div>
      </div>
      <footer class="slide-footnote">
        <div class="fn-text">対象期間：{m['period_full']}（{m['n_1y']}営業日）．「戻し幅」は1%変動に対し反対方向へ何%戻るかを示す指標（正の値がリバーサル，エラーバーは±1標準誤差）．大幅変動時はリターンの絶対値が日次2%以上（全営業日の{m['d1_ext_pct']}），週次3%以上（同{m['w1_ext_pct']}）と定義．</div>
        <div class="slide-num">11 / 11</div>
      </footer>
    </section>
  </div>

</main>

<div class="lightbox" id="lightbox">
  <img id="lightboxImg" src="" alt="拡大図表">
  <button class="lightbox-close" id="lightboxClose">閉じる</button>
</div>

<script>
(function() {{
  const frames = Array.from(document.querySelectorAll('.slide-frame'));
  const total = frames.length;
  const pageInd = document.getElementById('pageIndicator');
  const modeBtn = document.getElementById('modeBtn');
  let current = 1;
  let presentMode = false;

  function setPage(idx) {{
    current = Math.max(1, Math.min(total, idx));
    pageInd.textContent = current + ' / ' + total;
    frames.forEach((f, i) => f.classList.toggle('current', i + 1 === current));
    if (!presentMode) {{
      frames[current - 1].scrollIntoView({{ behavior: 'smooth', block: 'center' }});
    }}
  }}

  modeBtn.addEventListener('click', () => {{
    presentMode = !presentMode;
    document.body.classList.toggle('present-mode', presentMode);
    modeBtn.classList.toggle('active', presentMode);
    modeBtn.textContent = presentMode ? '一覧表示' : 'スライド送り';
    setPage(current);
  }});

  document.getElementById('prevBtn').addEventListener('click', () => setPage(current - 1));
  document.getElementById('nextBtn').addEventListener('click', () => setPage(current + 1));
  document.getElementById('printBtn').addEventListener('click', () => window.print());

  document.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === 'PageDown') setPage(current + 1);
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') setPage(current - 1);
    if (e.key === 'Escape') document.getElementById('lightbox').classList.remove('open');
  }});

  const io = new IntersectionObserver((entries) => {{
    if (presentMode) return;
    let best = null;
    entries.forEach((e) => {{
      if (e.isIntersecting && (!best || e.intersectionRatio > best.intersectionRatio)) best = e;
    }});
    if (best) {{
      const idx = parseInt(best.target.getAttribute('data-idx'), 10);
      if (!isNaN(idx)) {{
        current = idx;
        pageInd.textContent = current + ' / ' + total;
      }}
    }}
  }}, {{ threshold: [0.4, 0.7] }});
  frames.forEach((f) => io.observe(f));

  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lightboxImg');
  document.querySelectorAll('.panel img').forEach((img) => {{
    img.addEventListener('click', () => {{
      lbImg.src = img.src;
      lb.classList.add('open');
    }});
  }});
  document.getElementById('lightboxClose').addEventListener('click', () => lb.classList.remove('open'));
  lb.addEventListener('click', (e) => {{ if (e.target === lb) lb.classList.remove('open'); }});
}})();
</script>
</body>
</html>
"""


def main() -> None:
    """全11枚ストーリーの図表および 16:9 HTML プレゼンテーションを生成する."""
    audit_path = DATA_DIR / "topix_openclose_audit.csv"
    inv_path = DATA_DIR / "weekly_investor_topix_audit.csv"
    if not audit_path.exists():
        raise FileNotFoundError(f"監査パネルが見つかりません: {audit_path}")
    if not inv_path.exists():
        raise FileNotFoundError(f"投資部門別週次監査パネルが見つかりません: {inv_path}")
    panel_df = pd.read_csv(audit_path, parse_dates=["Date"])
    inv_df = pd.read_csv(inv_path, parse_dates=["DateFrom", "DateTo", "DateAnnounce"])

    print("[1/2] Generating 11-slide figures...")
    fig_paths, metrics = generate_figures(panel_df, inv_df)
    uris = {k: _to_uri(v) for k, v in fig_paths.items()}
    print(f"      Window: {metrics['period_full']} (n={metrics['n_1y']})")
    for k, p in fig_paths.items():
        img = mpimg.imread(p)
        h, w = img.shape[0], img.shape[1]
        print(f"      {k:18s}: {w:4d}x{h:4d} (w/h={w/h:.2f}) -> {p.name}")

    print("[2/2] Building 11-slide 16:9 HTML presentation deck...")
    html_text = _build_deck_html(uris, metrics)
    DECK_HTML_PATH.write_text(html_text, encoding="utf-8")
    size_kb = DECK_HTML_PATH.stat().st_size / 1024.0
    print(f"      Saved presentation deck: {DECK_HTML_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
