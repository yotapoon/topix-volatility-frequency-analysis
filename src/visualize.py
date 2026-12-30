"""TOPIX Open/Close 分析結果の可視化モジュール."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager

from src.config import CASE_STUDY_WINDOWS, FIGURES_DIR, KEY_EVENT_MARKERS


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


def plot_rolling_volatility_and_share(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """60営業日ローリング年率ボラティリティと夜間分散シェアの時系列推移."""
    elig = df.loc[df["is_eligible_return"]].copy()

    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(13, 10.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0, 0.8]}
    )

    # Panel 1: 60営業日ローリング年率ボラティリティ
    ax1.plot(elig["Date"], elig["vol_cc_60d_ann"] * 100, label="日次全体 (Close-to-Close)", color="#1f2937", lw=1.6)
    ax1.plot(elig["Date"], elig["vol_on_60d_ann"] * 100, label="夜間 (Close-to-Open)", color="#2563eb", lw=1.4)
    ax1.plot(elig["Date"], elig["vol_id_60d_ann"] * 100, label="日中 (Open-to-Close)", color="#dc2626", lw=1.4)
    ax1.set_ylabel("年率ボラティリティ (%)")
    ax1.set_title("TOPIX 60営業日ローリング年率ボラティリティおよび夜間／日中駆動シェア推移", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left", ncol=3, frameon=True)

    # Panel 2: 独立分散ベース夜間シェア Var(ON) / (Var(ON) + Var(ID))
    ax2.plot(
        elig["Date"],
        elig["indep_var_share_on_60d"] * 100,
        label="60日ローリング 夜間分散シェア: Var(ON) / [Var(ON) + Var(ID)]",
        color="#2563eb",
        lw=1.4,
    )
    ax2.plot(
        elig["Date"],
        elig["indep_var_share_on_120d"] * 100,
        label="120日ローリング 夜間分散シェア",
        color="#0f766e",
        lw=1.6,
        alpha=0.85,
    )
    ax2.axhline(50.0, color="#6b7280", ls="--", lw=1.0, label="50% 基準線 (夜間=日中)")
    ax2.set_ylabel("夜間分散シェア (%)")
    ax2.set_ylim(10, 90)
    ax2.legend(loc="upper left", ncol=2, frameon=True)

    # Panel 3: 60営業日ローリング相関係数 Corr(ON, ID)
    ax3.plot(elig["Date"], elig["corr_on_id_60d"], label="60日ローリング相関 Corr(夜間, 日中)", color="#7c3aed", lw=1.3)
    ax3.axhline(0.0, color="#6b7280", ls="--", lw=1.0)
    ax3.set_ylabel("相関係数")
    ax3.set_ylim(-0.65, 0.65)
    ax3.legend(loc="upper left", frameon=True)

    # 主要イベントの縦線（ラベルの重なりを防ぐため段差配置）
    marker_colors = ["#b91c1c", "#d97706"]
    y_top = ax1.get_ylim()[1]
    ax1.set_ylim(ax1.get_ylim()[0], y_top * 1.12)
    y_positions = [ax1.get_ylim()[1] * 0.96, ax1.get_ylim()[1] * 0.84]
    for idx, (lbl, dt_str) in enumerate(KEY_EVENT_MARKERS.items()):
        dt = pd.Timestamp(dt_str)
        c = marker_colors[idx % len(marker_colors)]
        for ax in (ax1, ax2, ax3):
            ax.axvline(dt, color=c, ls=":", lw=1.3, alpha=0.85)
        ax1.text(
            dt,
            y_positions[idx % len(y_positions)],
            f" {lbl}",
            color=c,
            fontsize=8.5,
            va="top",
            ha="left",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1.5},
        )

    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()

    path = out_dir / "fig01_rolling_volatility_and_share.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_yearly_variance_decomposition(yearly_df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """年次別の夜間・日中ボラティリティと分散分解推移."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 8.5), sharex=True)

    x = np.arange(len(yearly_df))
    width = 0.36

    # Panel 1: 年率ボラティリティ比較
    ax1.bar(x - width / 2, yearly_df["vol_on_ann"] * 100, width=width, label="夜間ボラティリティ (年率%)", color="#2563eb")
    ax1.bar(x + width / 2, yearly_df["vol_id_ann"] * 100, width=width, label="日中ボラティリティ (年率%)", color="#dc2626")
    ax1.plot(x, yearly_df["vol_cc_ann"] * 100, marker="o", color="#111827", lw=1.6, label="日次全体 (Close-to-Close)")
    ax1.set_ylabel("年率ボラティリティ (%)")
    ax1.set_title("年次別 TOPIX 夜間／日中ボラティリティおよび分散寄与構造", fontsize=12, fontweight="bold")
    ax1.legend(loc="upper left", ncol=3, frameon=True)

    # Panel 2: 日次分散の寄与分解（bp^2 ベース）
    var_on = yearly_df["var_on_daily_bp2"].to_numpy()
    var_id = yearly_df["var_id_daily_bp2"].to_numpy()
    cov2 = yearly_df["cov2_on_id_daily_bp2"].to_numpy()

    ax2.bar(x, var_on, width=0.55, label="Var(夜間)", color="#2563eb", alpha=0.88)
    ax2.bar(x, var_id, width=0.55, bottom=var_on, label="Var(日中)", color="#dc2626", alpha=0.88)
    # 2Cov は正負両面を取りうるため符号に応じて配置
    cov_pos = np.maximum(cov2, 0.0)
    cov_neg = np.minimum(cov2, 0.0)
    ax2.bar(x, cov_pos, width=0.55, bottom=var_on + var_id, label="2Cov(夜間, 日中) [正]", color="#10b981", alpha=0.85)
    ax2.bar(x, cov_neg, width=0.55, bottom=0.0, label="2Cov(夜間, 日中) [負]", color="#f59e0b", alpha=0.85)
    ax2.plot(x, yearly_df["var_cc_daily_bp2"], marker="s", color="#111827", lw=1.4, label="合計 Var(日次)")
    ax2.axhline(0.0, color="#374151", lw=0.8)
    ax2.set_ylabel("日次分散 (bp²)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(yearly_df["group"].tolist(), rotation=0)
    ax2.legend(loc="upper left", ncol=3, frameon=True)

    # 各年の夜間独立シェアを注記（上部余白を確保）
    max_bar_y = float(np.max(np.maximum(var_on + var_id + cov_pos, yearly_df["var_cc_daily_bp2"].to_numpy())))
    ax2.set_ylim(ax2.get_ylim()[0], max_bar_y * 1.24)
    for i, share in enumerate(yearly_df["indep_var_share_on"] * 100):
        top_y = max(var_on[i] + var_id[i] + cov_pos[i], yearly_df["var_cc_daily_bp2"].iloc[i])
        ax2.text(i, top_y + max_bar_y * 0.025, f"ON\n{share:.0f}%", ha="center", va="bottom", fontsize=8, color="#1d4ed8")

    plt.tight_layout()
    path = out_dir / "fig02_yearly_variance_decomposition.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_halfyear_and_regime_comparison(
    halfyear_df: pd.DataFrame, regime_df: pd.DataFrame, out_dir: Path = FIGURES_DIR
) -> Path:
    """半期別推移と参考レジーム比較（Pre-BOJ vs Post-BOJ vs Post-BOJ ex Aug2024）."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: 半期別ボラティリティ
    x1 = np.arange(len(halfyear_df))
    ax1.plot(x1, halfyear_df["vol_cc_ann"] * 100, marker="o", ms=4, color="#111827", lw=1.6, label="日次全体 (CC)")
    ax1.plot(x1, halfyear_df["vol_on_ann"] * 100, marker="s", ms=4, color="#2563eb", lw=1.5, label="夜間 (ON)")
    ax1.plot(x1, halfyear_df["vol_id_ann"] * 100, marker="^", ms=4, color="#dc2626", lw=1.5, label="日中 (ID)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(halfyear_df["group"].tolist(), rotation=55, ha="right", fontsize=8)
    ax1.set_ylabel("年率ボラティリティ (%)")
    ax1.set_title("半期別 ボラティリティ推移 (夜間 vs 日中)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True)

    # Right: 参考レジーム比較
    target_groups = [
        "Pre_BOJ_All (<=2024-07-31)",
        "Pre_BOJ_2Y (2022-08~2024-07)",
        "Post_BOJ_All (>=2024-08-01)",
        "Post_BOJ_Ex_Aug2024 (>=2024-09-01)",
        "Post_Trump_Tariff (>=2025-04-01)",
    ]
    short_labels = ["日銀前\n(全期間)", "日銀前\n(直前2年)", "日銀後\n(24/08~)", "日銀後\n(24/08除)", "トランプ後\n(25/04~)"]
    sub_reg = regime_df.set_index("group").reindex(target_groups).reset_index()

    x2 = np.arange(len(sub_reg))
    w = 0.26
    ax2.bar(x2 - w, sub_reg["vol_cc_ann"] * 100, width=w, label="日次全体 (CC)", color="#374151")
    ax2.bar(x2, sub_reg["vol_on_ann"] * 100, width=w, label="夜間 (ON)", color="#2563eb")
    ax2.bar(x2 + w, sub_reg["vol_id_ann"] * 100, width=w, label="日中 (ID)", color="#dc2626")

    max_reg_y = float(sub_reg[["vol_cc_ann", "vol_on_ann", "vol_id_ann"]].max().max() * 100)
    ax2.set_ylim(0, max_reg_y * 1.20)
    for i in range(len(sub_reg)):
        sh = sub_reg["indep_var_share_on"].iloc[i] * 100
        y_top = max(
            sub_reg["vol_cc_ann"].iloc[i],
            sub_reg["vol_on_ann"].iloc[i],
            sub_reg["vol_id_ann"].iloc[i],
        ) * 100
        if np.isfinite(sh):
            ax2.text(i, y_top + 0.6, f"ON\n{sh:.0f}%", ha="center", va="bottom", fontsize=8, color="#1d4ed8")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_labels, fontsize=8.5)
    ax2.set_ylabel("年率ボラティリティ (%)")
    ax2.set_title("参考レジーム別 ボラティリティと夜間シェア", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    path = out_dir / "fig03_halfyear_regime_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_reversal_conditional_bars(
    by_threshold_df: pd.DataFrame, by_regime_df: pd.DataFrame, out_dir: Path = FIGURES_DIR
) -> Path:
    """大幅変動翌日のリバーサル（夜間 vs 日中）比較グラフ."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))

    # Panel 1: 統計的閾値別の翌日符号反転リターン（正＝逆張り，負＝継続）
    picks = [
        ("Abs>=2%", "Drop (r<=-2%)", "急落\n(r<=-2%)"),
        ("Abs>=2%", "Rally (r>=+2%)", "急騰\n(r>=+2%)"),
        ("RollingZ>=2.0", "Drop (z<=-2.0)", "急落\n(z<=-2.0)"),
        ("RollingZ>=2.0", "Rally (z>=+2.0)", "急騰\n(z>=+2.0)"),
        ("Quantile_5%", "Drop (Bottom 5%)", "下位5%\n急落"),
        ("Quantile_5%", "Rally (Top 5%)", "上位5%\n急騰"),
    ]
    rows = []
    labels = []
    for g, s, lbl in picks:
        m = by_threshold_df[(by_threshold_df["group"] == g) & (by_threshold_df["subset"] == s)]
        if not m.empty:
            r = m.iloc[0]
            rows.append(r)
            labels.append(f"{lbl}\n(n={int(r['n_obs'])})")

    sub_df = pd.DataFrame(rows)
    x = np.arange(len(sub_df))
    w = 0.25

    ax1.bar(
        x - w,
        sub_df["mean_rev_cc"] * 100,
        width=w,
        yerr=sub_df["se_rev_cc"] * 100,
        capsize=3,
        label="翌日合計 (CC)",
        color="#374151",
    )
    ax1.bar(
        x,
        sub_df["mean_rev_on"] * 100,
        width=w,
        yerr=sub_df["se_rev_on"] * 100,
        capsize=3,
        label="翌日夜間 (ON)",
        color="#2563eb",
    )
    ax1.bar(
        x + w,
        sub_df["mean_rev_id"] * 100,
        width=w,
        yerr=sub_df["se_rev_id"] * 100,
        capsize=3,
        label="翌日日中 (ID)",
        color="#dc2626",
    )
    ax1.axhline(0.0, color="#111827", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("翌日リバーサルリターン平均 (%) [正=逆張り]")
    ax1.set_title("大幅変動翌日のリバーサル分解（全期間・±1SE）", fontsize=11, fontweight="bold")
    ax1.legend(loc="best", frameon=True)

    # Panel 2: 日銀ショック前 vs 以降での比較（Abs>=2% および RollingZ>=2.0）
    reg_picks = [
        ("Pre_BOJ (<=2024-07-31)", "Abs>=2%_Drop", "日銀前\nr<=-2%"),
        ("Post_BOJ (>=2024-08-01)", "Abs>=2%_Drop", "日銀後\nr<=-2%"),
        ("Pre_BOJ (<=2024-07-31)", "Abs>=2%_Rally", "日銀前\nr>=+2%"),
        ("Post_BOJ (>=2024-08-01)", "Abs>=2%_Rally", "日銀後\nr>=+2%"),
        ("Pre_BOJ (<=2024-07-31)", "RollingZ>=2.0_Drop", "日銀前\nz<=-2"),
        ("Post_BOJ (>=2024-08-01)", "RollingZ>=2.0_Drop", "日銀後\nz<=-2"),
    ]
    r_rows = []
    r_labels = []
    for g, s, lbl in reg_picks:
        m = by_regime_df[(by_regime_df["group"] == g) & (by_regime_df["subset"] == s)]
        if not m.empty:
            r = m.iloc[0]
            r_rows.append(r)
            r_labels.append(f"{lbl}\n(n={int(r['n_obs'])})")

    sub_reg = pd.DataFrame(r_rows)
    x2 = np.arange(len(sub_reg))
    ax2.bar(
        x2 - w,
        sub_reg["mean_rev_cc"] * 100,
        width=w,
        yerr=sub_reg["se_rev_cc"] * 100,
        capsize=3,
        label="翌日合計 (CC)",
        color="#374151",
    )
    ax2.bar(
        x2,
        sub_reg["mean_rev_on"] * 100,
        width=w,
        yerr=sub_reg["se_rev_on"] * 100,
        capsize=3,
        label="翌日夜間 (ON)",
        color="#2563eb",
    )
    ax2.bar(
        x2 + w,
        sub_reg["mean_rev_id"] * 100,
        width=w,
        yerr=sub_reg["se_rev_id"] * 100,
        capsize=3,
        label="翌日日中 (ID)",
        color="#dc2626",
    )
    ax2.axhline(0.0, color="#111827", lw=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(r_labels, fontsize=8.5)
    ax2.set_ylabel("翌日リバーサルリターン平均 (%) [正=逆張り]")
    ax2.set_title("日銀ショック前後での大幅変動翌日リバーサル比較", fontsize=11, fontweight="bold")
    ax2.legend(loc="best", frameon=True)

    plt.tight_layout()
    path = out_dir / "fig04_reversal_conditional_bars.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_scatter_prev_vs_next(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """前日リターンと翌日夜間／翌日日中リターンの散布図および回帰直線."""
    elig = df.loc[df["is_eligible_next_day"]].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), sharex=True, sharey=True)

    normal = elig.loc[elig["event_window"] == "Other"]
    boj = elig.loc[elig["event_window"] == "boj_shock_2024"]
    trump = elig.loc[elig["event_window"] == "trump_shock_2025"]

    for ax, col, title, line_color in [
        (ax1, "next_log_ret_on", "前日リターン (CC) vs 翌日夜間リターン (ON)", "#2563eb"),
        (ax2, "next_log_ret_id", "前日リターン (CC) vs 翌日日中リターン (ID)", "#dc2626"),
    ]:
        ax.scatter(
            normal["log_ret_cc"] * 100,
            normal[col] * 100,
            s=10,
            alpha=0.25,
            color="#6b7280",
            label="通常日・その他",
        )
        ax.scatter(
            boj["log_ret_cc"] * 100,
            boj[col] * 100,
            s=42,
            alpha=0.9,
            color="#b91c1c",
            marker="^",
            label="日銀ショック期 (2024/08)",
        )
        ax.scatter(
            trump["log_ret_cc"] * 100,
            trump[col] * 100,
            s=42,
            alpha=0.9,
            color="#d97706",
            marker="s",
            label="トランプショック期 (2025/04)",
        )

        # 全期間線形回帰
        x_all = elig["log_ret_cc"].to_numpy() * 100
        y_all = elig[col].to_numpy() * 100
        slope, intercept = np.polyfit(x_all, y_all, 1)
        x_grid = np.linspace(np.min(x_all), np.max(x_all), 100)
        ax.plot(x_grid, intercept + slope * x_grid, color=line_color, lw=1.8, label=f"全期間回帰 (傾き={slope:.3f})")

        # 大幅変動日 (|r|>=2%) 回帰
        ext = elig.loc[elig["flag_abs_ge_2pct"]]
        if len(ext) >= 5:
            x_e = ext["log_ret_cc"].to_numpy() * 100
            y_e = ext[col].to_numpy() * 100
            s_e, i_e = np.polyfit(x_e, y_e, 1)
            ax.plot(x_grid, i_e + s_e * x_grid, color="#111827", ls="--", lw=1.5, label=f"|r|>=2% 回帰 (傾き={s_e:.3f})")

        ax.axhline(0.0, color="#374151", lw=0.8)
        ax.axvline(0.0, color="#374151", lw=0.8)
        ax.set_xlabel("当日 (t) 日次対数リターン r_CC (%)")
        ax.set_ylabel("翌日 (t+1) 対数リターン (%)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    path = out_dir / "fig05_scatter_prev_vs_next_on_id.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_case_studies(case_studies: dict[str, pd.DataFrame], out_dir: Path = FIGURES_DIR) -> Path:
    """日銀ショック（2024/08）およびトランプショック（2025/04）の日次夜間・日中分解図."""
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 9.2))

    specs = [
        ("boj_shock_2024", "ケーススタディ1: 日銀ショック局面 (2024年7月末〜8月中旬) の夜間／日中分解"),
        ("trump_shock_2025", "ケーススタディ2: トランプ関税ショック局面 (2025年3月末〜4月下旬) の夜間／日中分解"),
    ]

    for ax, (key, title) in zip(axes, specs):
        sub = case_studies[key].copy()
        if sub.empty:
            ax.set_title(f"{title} (データなし)")
            continue

        x = np.arange(len(sub))
        labels = sub["Date"].dt.strftime("%m/%d").tolist()
        r_on = sub["log_ret_on"].to_numpy() * 100
        r_id = sub["log_ret_id"].to_numpy() * 100
        r_cc = sub["log_ret_cc"].to_numpy() * 100

        w = 0.36
        ax.bar(x - w / 2, r_on, width=w, label="夜間リターン (Close→Open)", color="#2563eb", alpha=0.9)
        ax.bar(x + w / 2, r_id, width=w, label="日中リターン (Open→Close)", color="#dc2626", alpha=0.9)
        ax.plot(x, r_cc, marker="o", ms=4.5, color="#111827", lw=1.6, label="日次合計 (Close→Close)")
        ax.axhline(0.0, color="#374151", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("対数リターン (%)")
        ax.set_title(title, fontsize=11.5, fontweight="bold")

        # 右軸に TOPIX 終値水準
        ax_r = ax.twinx()
        ax_r.plot(x, sub["ClosePrice"], color="#059669", ls="--", lw=1.4, alpha=0.8, label="TOPIX 終値 (右軸)")
        ax_r.set_ylabel("TOPIX 終値 (pt)", color="#059669")
        ax_r.tick_params(axis="y", labelcolor="#059669")
        ax_r.grid(False)

        # 凡例統合
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower right", ncol=2, fontsize=8.5, frameon=True)

    plt.tight_layout()
    path = out_dir / "fig06_case_studies_boj_trump.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_overnight_capping_and_noncapped(
    panel_df: pd.DataFrame, noncap_df: pd.DataFrame, out_dir: Path = FIGURES_DIR
) -> Path:
    """TOPIX始値の特別気配キャップ（±2%）の可視化と非キャップ日でのレジーム比較."""
    elig = panel_df.loc[panel_df["is_eligible_return"]].copy()
    pre = elig.loc[elig["regime_boj_ref"] == "Pre_BOJ (<=2024-07-31)"]
    post = elig.loc[elig["regime_boj_ref"] == "Post_BOJ (>=2024-08-01)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: 夜間リターン vs 日中リターン散布図（±2%の壁を可視化）
    ax1.scatter(pre["simple_ret_on"] * 100, pre["simple_ret_id"] * 100, s=11, alpha=0.3, color="#6b7280", label="日銀前 (<=2024/07)")
    ax1.scatter(post["simple_ret_on"] * 100, post["simple_ret_id"] * 100, s=18, alpha=0.65, color="#dc2626", label="日銀後 (>=2024/08)")
    ax1.axvline(-2.0, color="#2563eb", ls="--", lw=1.2, label="±2.0% 付近 (特別気配の目安)")
    ax1.axvline(2.0, color="#2563eb", ls="--", lw=1.2)
    ax1.axhline(0.0, color="#374151", lw=0.8)
    ax1.axvline(0.0, color="#374151", lw=0.8)
    ax1.set_xlabel("当日夜間リターン (Close→Open, 単純%)")
    ax1.set_ylabel("当日日中リターン (Open→Close, 単純%)")
    ax1.set_title("TOPIX 夜間リターンの±2%キャッピング構造と日中への波及", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Right: 非キャップ日 (|r_on|<1.5%) に限定した日銀前後ボラティリティと相関係数比較
    picks = [
        ("NonCap(|r_on|<1.5%)_Pre_BOJ_2Y", "非キャップ日\n日銀前(2Y)"),
        ("NonCap(|r_on|<1.5%)_Post_BOJ_All", "非キャップ日\n日銀後(全)"),
        ("Normal(|r_cc|<2% & |r_on|<1.5%)_Pre_BOJ_2Y", "通常日限定\n日銀前(2Y)"),
        ("Normal(|r_cc|<2% & |r_on|<1.5%)_Post_BOJ_All", "通常日限定\n日銀後(全)"),
    ]
    sub = noncap_df.set_index("group").reindex([p[0] for p in picks]).reset_index()
    labels = [p[1] for p in picks]

    x = np.arange(len(sub))
    w = 0.28
    ax2.bar(x - w / 2, sub["vol_on_ann"] * 100, width=w, label="夜間ボラ (年率%)", color="#2563eb")
    ax2.bar(x + w / 2, sub["vol_id_ann"] * 100, width=w, label="日中ボラ (年率%)", color="#dc2626")
    ax2.set_ylabel("年率ボラティリティ (%)")
    ax2.set_ylim(0, max(float(sub[["vol_on_ann", "vol_id_ann"]].max().max() * 100) * 1.35, 18.0))
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_title("特別気配キャップ除外後の日銀前後比較（ボラと相関）", fontsize=11, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.plot(x, sub["corr_on_id"], marker="D", ms=6.5, color="#7c3aed", lw=1.8, label="相関 Corr(ON, ID) [右軸]")
    ax2_r.set_ylabel("相関係数 Corr(ON, ID)", color="#7c3aed")
    ax2_r.tick_params(axis="y", labelcolor="#7c3aed")
    ax2_r.set_ylim(0.0, 0.60)
    ax2_r.grid(False)

    for i, cval in enumerate(sub["corr_on_id"]):
        if np.isfinite(cval):
            ax2_r.text(i, cval + 0.025, f"r={cval:.2f}", ha="center", va="bottom", fontsize=8.5, color="#5b21b6", fontweight="bold")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2, frameon=True)

    plt.tight_layout()
    path = out_dir / "fig07_overnight_capping_and_noncapped.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_all_figures(
    panel_df: pd.DataFrame,
    var_tables: dict[str, pd.DataFrame],
    rev_tables: dict[str, pd.DataFrame],
    case_studies: dict[str, pd.DataFrame],
    cap_tables: dict[str, pd.DataFrame],
    out_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """全グラフを生成して保存パスのリストを返す."""
    _configure_japanese_font()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_rolling_volatility_and_share(panel_df, out_dir),
        plot_yearly_variance_decomposition(var_tables["yearly"], out_dir),
        plot_halfyear_and_regime_comparison(
            var_tables["halfyear"], var_tables["overall_and_regime"], out_dir
        ),
        plot_reversal_conditional_bars(
            rev_tables["by_threshold"], rev_tables["by_regime"], out_dir
        ),
        plot_scatter_prev_vs_next(panel_df, out_dir),
        plot_case_studies(case_studies, out_dir),
        plot_overnight_capping_and_noncapped(panel_df, cap_tables["noncapped_regime"], out_dir),
    ]
    return paths
