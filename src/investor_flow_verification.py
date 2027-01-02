"""Slide 7 背景要因仮説の投資部門別売買動向（TradesByInvestor）による直接検証モジュール.

監査性原則（Audibility First Policy）に基づき，東証一部（0101）＋プライム（0111）の
全週次レコードを欠損・非適格フラグ付きで母集団として保持したうえで，
Slide 7 の各背景要因仮説を以下の6観点で定量検証する．

  1. 主体別の「当週即時反応（b2）」vs「翌週遅延反応（b1）」偏回帰分解（H1, H4, H5, H6）
  2. 下落週後 vs 上昇週後の非対称反応（H4 対称性, H5 利確/押し目, H6 買い方向限定）
  3. 日中 vs 夜間の時間帯対応および週次リバーサルのフロー説明力（H4 日中執行, H2/H7）
  4. 月末・四半期末週 vs 通常週のリバランス検証（H4 機械的リバランス）
  5. 2024/8前後の需給構造シフト（フロー規模・持続性・順張り減退：H7 環境依存）
  6. 前週フローから翌週リターン（および公表日以降）への予測力・価格圧力検証
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

try:
    _script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _script_dir = os.getcwd()
_project_root = os.path.abspath(os.path.join(_script_dir, ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.config import DATA_DIR, TABLES_DIR, ensure_output_dirs
from src.data_loader import create_jquants_engine

INVESTOR_CATS: list[tuple[str, str]] = [
    ("TrustBanks", "信託銀行"),
    ("InsuranceCos", "生損保"),
    ("Individuals", "個人"),
    ("BusinessCos", "事業法人"),
    ("InvestmentTrusts", "投資信託"),
    ("Foreigners", "海外投資家"),
    ("Proprietary", "自己"),
    ("CityBKsRegionalBKsEtc", "都銀・地銀等"),
    ("SecuritiesCos", "証券会社"),
    ("OtherCos", "その他法人"),
    ("OtherFinancialInstitutions", "その他金融機関"),
]

OTHER_CATS: list[str] = [
    "CityBKsRegionalBKsEtc",
    "SecuritiesCos",
    "OtherCos",
    "OtherFinancialInstitutions",
]

MAIN_CATS: list[tuple[str, str]] = INVESTOR_CATS[:7]


def _ols_hac(y: np.ndarray, X: np.ndarray, max_lag: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """OLS係数・Newey-West HAC標準誤差・t値・R^2 を算出する."""
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    b = xtx_inv @ (X.T @ y)
    res = y - X @ b
    xu = X * res[:, None]
    S = xu.T @ xu
    L = min(max_lag, max(n - 1, 0))
    for lg in range(1, L + 1):
        wb = 1.0 - lg / (L + 1.0)
        g = xu[lg:].T @ xu[:-lg]
        S = S + wb * (g + g.T)
    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    t_stat = np.where(se > 0, b / se, np.nan)
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(res ** 2)) / sst if sst > 0 else np.nan
    return b, se, t_stat, r2


def _fetch_trades_by_investor(market_codes: tuple[str, ...] = ("0101", "0111")) -> pd.DataFrame:
    """TradesByInvestor テーブルから対象市場コードの全週次レコードを取得する."""
    eng = create_jquants_engine()
    in_clause = ", ".join(f"'{c}'" for c in market_codes)
    sql = f"""
    SELECT *
    FROM [TradesByInvestor]
    WHERE [MarketCode] IN ({in_clause})
    ORDER BY [DateFrom] ASC, [DateTo] ASC, [MarketCode] ASC;
    """
    with eng.connect() as conn:
        df = pd.read_sql(text(sql), conn)
    for c in ("DateAnnounce", "DateFrom", "DateTo"):
        df[c] = pd.to_datetime(df[c])
    df["MarketCode"] = df["MarketCode"].astype(str).str.strip()
    return df


def build_weekly_audit_panel(
    market_codes: tuple[str, ...] = ("0101", "0111"),
) -> pd.DataFrame:
    """投資部門別売買動向とTOPIX週次CC/ID/ONリターンを統合した監査パネルを構築する.

    母集団の全週レコードを保持し，欠損・異常・レジーム・月末フラグを付与する．
    """
    tbi = _fetch_trades_by_investor(market_codes)
    topix_path = DATA_DIR / "topix_openclose_audit.csv"
    topix = pd.read_csv(topix_path, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    topix_elig = topix.loc[topix["is_eligible_return"]].copy().reset_index(drop=True)

    # 月末・四半期末判定用（MarketCalendar由来の IsMonthEnd が topix にある）
    has_is_me = "IsMonthEnd" in topix.columns

    records: list[dict] = []
    for idx, row in tbi.iterrows():
        d_from, d_to, d_ann = row["DateFrom"], row["DateTo"], row["DateAnnounce"]
        sub_all = topix.loc[(topix["Date"] >= d_from) & (topix["Date"] <= d_to)]
        sub = topix_elig.loc[(topix_elig["Date"] >= d_from) & (topix_elig["Date"] <= d_to)]

        # 公表日（DateAnnounce）以降の翌日〜翌週末リターン（先読みバイアス排除チェック用）
        # DateAnnounce 当日の引け後に公表されるため，翌営業日以降の5営業日リターンを集計
        sub_post_ann = topix_elig.loc[topix_elig["Date"] > d_ann].head(5)

        total_one_side = pd.to_numeric(row["TotalTotal"], errors="coerce") / 2.0
        is_me_wk = bool(pd.to_numeric(sub_all["IsMonthEnd"], errors="coerce").fillna(0.0).max() > 0) if (has_is_me and len(sub_all) > 0) else False
        is_qe_wk = bool(is_me_wk and (d_to.month in (3, 6, 9, 12) or d_from.month in (3, 6, 9, 12)))

        rec: dict = {
            "week_idx": idx,
            "DateFrom": d_from,
            "DateTo": d_to,
            "DateAnnounce": d_ann,
            "MarketCode": row["MarketCode"],
            "n_topix_days": len(sub),
            "r_cc_pct": float(sub["log_ret_cc"].sum() * 100.0) if len(sub) > 0 else np.nan,
            "r_id_pct": float(sub["log_ret_id"].sum() * 100.0) if len(sub) > 0 else np.nan,
            "r_on_pct": float(sub["log_ret_on"].sum() * 100.0) if len(sub) > 0 else np.nan,
            "r_post_ann_5d_cc_pct": float(sub_post_ann["log_ret_cc"].sum() * 100.0) if len(sub_post_ann) == 5 else np.nan,
            "r_post_ann_5d_id_pct": float(sub_post_ann["log_ret_id"].sum() * 100.0) if len(sub_post_ann) == 5 else np.nan,
            "turnover_oku": float(total_one_side / 1e5) if pd.notna(total_one_side) else np.nan,
            "is_month_end_week": is_me_wk,
            "is_quarter_end_week": is_qe_wk,
        }
        for base, _ in INVESTOR_CATS:
            net_v = pd.to_numeric(row[f"{base}Net"], errors="coerce")
            tot_v = pd.to_numeric(row[f"{base}Total"], errors="coerce")
            rec[f"{base}_net_oku"] = float(net_v / 1e5) if pd.notna(net_v) else np.nan
            rec[f"{base}_net_ratio"] = float(net_v / total_one_side * 100.0) if (pd.notna(net_v) and pd.notna(total_one_side) and total_one_side > 0) else np.nan
            rec[f"{base}_share_pct"] = float(tot_v / (total_one_side * 2.0) * 100.0) if (pd.notna(tot_v) and pd.notna(total_one_side) and total_one_side > 0) else np.nan
        oth_net = sum(float(pd.to_numeric(row[f"{c}Net"], errors="coerce")) for c in OTHER_CATS)
        rec["Others_net_oku"] = oth_net / 1e5 if pd.notna(oth_net) else np.nan
        rec["Others_net_ratio"] = (oth_net / total_one_side * 100.0) if (pd.notna(oth_net) and pd.notna(total_one_side) and total_one_side > 0) else np.nan
        records.append(rec)

    df = pd.DataFrame(records)
    df["gap_from_prev_days"] = (df["DateFrom"] - df["DateTo"].shift(1)).dt.days
    df["is_duplicate_week"] = df.duplicated(subset=["DateFrom", "DateTo"], keep=False)
    df["is_eligible_week"] = (
        (~df["is_duplicate_week"])
        & (df["n_topix_days"] >= 1)
        & df["r_cc_pct"].notna()
        & df["turnover_oku"].notna()
        & (df["turnover_oku"] > 0)
    )
    df["is_down_week"] = df["r_cc_pct"] < 0.0
    df["regime"] = np.where(
        df["DateTo"] <= pd.Timestamp("2024-07-31"),
        "Pre_BOJ_2014_202407",
        "Post_BOJ_202408_202612",
    )
    df["is_2026"] = df["DateTo"] >= pd.Timestamp("2026-01-01")

    # 翌週リード列（監査パネルに全行保持）
    df["r_cc_next_pct"] = df["r_cc_pct"].shift(-1)
    df["r_id_next_pct"] = df["r_id_pct"].shift(-1)
    df["r_on_next_pct"] = df["r_on_pct"].shift(-1)
    df["is_next_month_end_week"] = df["is_month_end_week"].shift(-1)
    for base, _ in INVESTOR_CATS:
        df[f"{base}_net_oku_next"] = df[f"{base}_net_oku"].shift(-1)
        df[f"{base}_net_ratio_next"] = df[f"{base}_net_ratio"].shift(-1)
    df["is_eligible_pair"] = df["is_eligible_week"] & df["is_eligible_week"].shift(-1, fill_value=False)
    return df


def run_all_tests(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Slide 7 仮説検証のための全定量テストを実行し，結果DataFrame辞書を返す."""
    regimes = [
        ("2014/5-2024/7", df["DateTo"] <= pd.Timestamp("2024-07-31")),
        ("2024/8-2026/12", df["DateTo"] >= pd.Timestamp("2024-08-01")),
        ("2026", df["DateTo"] >= pd.Timestamp("2026-01-01")),
    ]

    # ------------------------------------------------------------------
    # Test 1: 当週即時反応(b2) vs 翌週遅延反応(b1) の偏回帰（売買代金比・億円の両方）
    # f_{i,t+1} = a + b1 * r_t + b2 * r_{t+1} + u
    # ------------------------------------------------------------------
    t1_rows = []
    for reg_name, m_reg in regimes:
        sub = df.loc[m_reg & df["is_eligible_pair"]].copy()
        n = len(sub)
        X = np.column_stack([np.ones(n), sub["r_cc_pct"].to_numpy(), sub["r_cc_next_pct"].to_numpy()])
        for base, jp in MAIN_CATS:
            for unit, col_suf in [("ratio_pct", "_net_ratio_next"), ("oku", "_net_oku_next")]:
                y = sub[f"{base}{col_suf}"].to_numpy(dtype=float)
                b, se, t_st, r2 = _ols_hac(y, X, max_lag=4)
                t1_rows.append(
                    {
                        "regime": reg_name,
                        "n": n,
                        "category": base,
                        "category_jp": jp,
                        "unit": unit,
                        "b1_lag_per_1pct": b[1],
                        "se_b1": se[1],
                        "t_b1": t_st[1],
                        "b2_contemp_per_1pct": b[2],
                        "se_b2": se[2],
                        "t_b2": t_st[2],
                        "r2": r2,
                    }
                )
    df_t1 = pd.DataFrame(t1_rows)

    # ------------------------------------------------------------------
    # Test 2: 下落週後 vs 上昇週後の非対称反応（当週・翌週それぞれ）
    # 翌週偏回帰: f_{t+1} = a + b1_dn*(1_{r_t<0}*dr_t) + b1_up*(1_{r_t>=0}*dr_t) + b2*r_{t+1}
    # 当週回帰:   f_t     = a + b0_dn*(1_{r_t<0}*dr_t) + b0_up*(1_{r_t>=0}*dr_t)
    # 符号規約: ここでは分かりやすく「-b（1%下落時の買越増／1%上昇時の売越増，正＝逆張り）」と生係数の両方を保持
    # ------------------------------------------------------------------
    t2_rows = []
    for reg_name, m_reg in regimes:
        sub = df.loc[m_reg & df["is_eligible_pair"]].copy()
        n = len(sub)
        r_t = sub["r_cc_pct"].to_numpy()
        r_next = sub["r_cc_next_pct"].to_numpy()
        dr_t = r_t - np.mean(r_t)
        m_dn = r_t < 0.0
        x_dn = np.where(m_dn, dr_t, 0.0)
        x_up = np.where(~m_dn, dr_t, 0.0)
        X_next = np.column_stack([np.ones(n), x_dn, x_up, r_next])
        X_same = np.column_stack([np.ones(n), x_dn, x_up])
        for base, jp in MAIN_CATS:
            # 売買代金比 (%) と 億円 の両方
            for unit, s_same, s_next in [("ratio_pct", "_net_ratio", "_net_ratio_next"), ("oku", "_net_oku", "_net_oku_next")]:
                y_next = sub[f"{base}{s_next}"].to_numpy(dtype=float)
                y_same = sub[f"{base}{s_same}"].to_numpy(dtype=float)
                bn, sen, tn, _ = _ols_hac(y_next, X_next, max_lag=4)
                bs, ses, ts, _ = _ols_hac(y_same, X_same, max_lag=4)
                t2_rows.append(
                    {
                        "regime": reg_name,
                        "n": n,
                        "category": base,
                        "category_jp": jp,
                        "unit": unit,
                        # 正＝逆張り（1%下落で買い増し／1%上昇で売り増し）
                        "lag_rev_dn": -bn[1],
                        "lag_rev_dn_t": -tn[1],
                        "lag_rev_up": -bn[2],
                        "lag_rev_up_t": -tn[2],
                        "same_rev_dn": -bs[1],
                        "same_rev_dn_t": -ts[1],
                        "same_rev_up": -bs[2],
                        "same_rev_up_t": -ts[2],
                        "mean_after_dn": float(np.mean(y_next[m_dn])),
                        "mean_after_up": float(np.mean(y_next[~m_dn])),
                    }
                )
    df_t2 = pd.DataFrame(t2_rows)

    # ------------------------------------------------------------------
    # Test 3: 日中 vs 夜間感応度 & 週次日中リバーサルのフロー説明力（Mediation）
    # (3A) f_{i,t} = a + g_id * r_id_t + g_on * r_on_t
    # (3B) r_id_{t+1} = a + beta * r_t + lambda * f_{i,t+1} (単体・全主要主体同時)
    # ------------------------------------------------------------------
    t3_rows = []
    for reg_name, m_reg in regimes:
        sub = df.loc[m_reg & df["is_eligible_pair"]].copy()
        n = len(sub)
        r_t = sub["r_cc_pct"].to_numpy()
        r_id_t = sub["r_id_pct"].to_numpy()
        r_on_t = sub["r_on_pct"].to_numpy()
        r_id_next = sub["r_id_next_pct"].to_numpy()
        r_on_next = sub["r_on_next_pct"].to_numpy()

        # Baseline weekly intraday & overnight reversion: r_{t+1} = a + beta * r_t
        b_id_base, _, t_id_base, r2_id_base = _ols_hac(r_id_next, np.column_stack([np.ones(n), r_t]), max_lag=4)
        b_on_base, _, t_on_base, r2_on_base = _ols_hac(r_on_next, np.column_stack([np.ones(n), r_t]), max_lag=4)
        X_idon = np.column_stack([np.ones(n), r_id_t, r_on_t])

        for base, jp in MAIN_CATS:
            f_t = sub[f"{base}_net_ratio"].to_numpy()
            f_next = sub[f"{base}_net_ratio_next"].to_numpy()
            bg, _, tg, r2_g = _ols_hac(f_t, X_idon, max_lag=4)
            # Mediation on r_id_{t+1}
            bm_id, _, tm_id, r2_m_id = _ols_hac(r_id_next, np.column_stack([np.ones(n), r_t, f_next]), max_lag=4)
            # Price pressure: F_t -> r_id_{t+1} and r_on_{t+1} controlling for r_t
            bp_id, _, tp_id, _ = _ols_hac(r_id_next, np.column_stack([np.ones(n), r_t, f_t]), max_lag=4)
            bp_on, _, tp_on, _ = _ols_hac(r_on_next, np.column_stack([np.ones(n), r_t, f_t]), max_lag=4)
            # Post-announce (no lookahead): F_t -> r_post_ann_5d_cc_pct
            sub_pa = sub.dropna(subset=["r_post_ann_5d_cc_pct"])
            if len(sub_pa) >= 15:
                bpa, _, tpa, _ = _ols_hac(
                    sub_pa["r_post_ann_5d_cc_pct"].to_numpy(),
                    np.column_stack([np.ones(len(sub_pa)), sub_pa[f"{base}_net_ratio"].to_numpy()]),
                    max_lag=4,
                )
                pa_b, pa_t = bpa[1], tpa[1]
            else:
                pa_b, pa_t = np.nan, np.nan

            t3_rows.append(
                {
                    "regime": reg_name,
                    "n": n,
                    "category": base,
                    "category_jp": jp,
                    "g_id_same": bg[1],
                    "t_g_id": tg[1],
                    "g_on_same": bg[2],
                    "t_g_on": tg[2],
                    "r2_idon_flow": r2_g,
                    "base_rev_id": -b_id_base[1],
                    "ctrl_rev_id": -bm_id[1],
                    "rev_id_absorbed": (-b_id_base[1]) - (-bm_id[1]),
                    "lambda_fnext_on_rid": bm_id[2],
                    "t_lambda_fnext": tm_id[2],
                    "pred_ft_on_rid_next": bp_id[2],
                    "t_pred_ft_rid": tp_id[2],
                    "pred_ft_on_ron_next": bp_on[2],
                    "t_pred_ft_ron": tp_on[2],
                    "post_ann_5d_beta": pa_b,
                    "post_ann_5d_t": pa_t,
                }
            )
    df_t3 = pd.DataFrame(t3_rows)

    # ------------------------------------------------------------------
    # Test 4 & 5: 月末週 vs 非月末週（H4）および 2024/8前後レジーム構造変化（H7）
    # ------------------------------------------------------------------
    t4_rows = []
    for reg_name, m_reg in regimes:
        sub = df.loc[m_reg & df["is_eligible_pair"]].copy()
        for wk_type, m_wk in [
            ("All", pd.Series(True, index=sub.index)),
            ("MonthEnd_NextWk", sub["is_next_month_end_week"].astype("boolean").fillna(False).to_numpy(dtype=bool)),
            ("NonMonthEnd_NextWk", (~sub["is_next_month_end_week"].astype("boolean").fillna(False)).to_numpy(dtype=bool)),
        ]:
            s = sub.loc[m_wk]
            n = len(s)
            if n < 8:
                continue
            r_t = s["r_cc_pct"].to_numpy()
            r_next = s["r_cc_next_pct"].to_numpy()
            r_id_next = s["r_id_next_pct"].to_numpy()
            b_cc, _, t_cc, _ = _ols_hac(r_next, np.column_stack([np.ones(n), r_t]), max_lag=2)
            b_id, _, t_id, _ = _ols_hac(r_id_next, np.column_stack([np.ones(n), r_t]), max_lag=2)
            X_tb = np.column_stack([np.ones(n), r_t, r_next])
            b_tb, _, t_tb, _ = _ols_hac(s["TrustBanks_net_ratio_next"].to_numpy(), X_tb, max_lag=2)
            b_tb_oku, _, _, _ = _ols_hac(s["TrustBanks_net_oku_next"].to_numpy(), X_tb, max_lag=2)
            t4_rows.append(
                {
                    "regime": reg_name,
                    "week_type": wk_type,
                    "n": n,
                    "topix_rev_cc": -b_cc[1],
                    "topix_rev_cc_t": -t_cc[1],
                    "topix_rev_id": -b_id[1],
                    "topix_rev_id_t": -t_id[1],
                    "trust_b1_ratio": b_tb[1],
                    "trust_b1_t": t_tb[1],
                    "trust_b1_oku": b_tb_oku[1],
                }
            )
    df_t4_me = pd.DataFrame(t4_rows)

    # レジーム別フロー基本構造（平均・標準偏差・自己相関・売買シェア：売買代金比 & 億円）
    t5_rows = []
    for reg_name, m_reg in regimes:
        sub = df.loc[m_reg & df["is_eligible_week"]].copy()
        for base, jp in MAIN_CATS:
            fr = sub[f"{base}_net_ratio"]
            fo = sub[f"{base}_net_oku"]
            sh = sub[f"{base}_share_pct"]
            t5_rows.append(
                {
                    "regime": reg_name,
                    "n": len(sub),
                    "category": base,
                    "category_jp": jp,
                    "share_pct_mean": float(sh.mean()),
                    "mean_ratio_pct": float(fr.mean()),
                    "std_ratio_pct": float(fr.std(ddof=1)),
                    "ac1_ratio": float(fr.autocorr(lag=1)),
                    "mean_oku": float(fo.mean()),
                    "std_oku": float(fo.std(ddof=1)),
                    "ac1_oku": float(fo.autocorr(lag=1)),
                }
            )
    df_t5_reg = pd.DataFrame(t5_rows)

    return {
        "t1_lag_contemp": df_t1,
        "t2_asymmetry": df_t2,
        "t3_idon_mediation": df_t3,
        "t4_monthend": df_t4_me,
        "t5_regime_flow": df_t5_reg,
    }


def main() -> None:
    ensure_output_dirs()
    df_audit = build_weekly_audit_panel(("0101", "0111"))
    df_audit.to_csv(DATA_DIR / "weekly_investor_topix_audit.csv", index=False, encoding="utf-8-sig")

    print("=== DATA AUDIT (0101 + 0111) ===")
    print(
        f"Total weeks: {len(df_audit)}, eligible: {df_audit['is_eligible_week'].sum()}, "
        f"eligible pairs: {df_audit['is_eligible_pair'].sum()}, duplicates: {df_audit['is_duplicate_week'].sum()}, "
        f"range: {df_audit['DateFrom'].min().date()} .. {df_audit['DateTo'].max().date()}"
    )
    gaps = df_audit.loc[df_audit["gap_from_prev_days"] > 5, ["DateFrom", "DateTo", "gap_from_prev_days"]]
    print(f"Calendar gaps > 5 days (e.g. Golden Week / New Year): {len(gaps)}")

    res = run_all_tests(df_audit)
    res["t1_lag_contemp"].to_csv(TABLES_DIR / "13_investor_lag_contemp_regression.csv", index=False, encoding="utf-8-sig")
    res["t2_asymmetry"].to_csv(TABLES_DIR / "14_investor_asymmetry_regression.csv", index=False, encoding="utf-8-sig")
    res["t3_idon_mediation"].to_csv(TABLES_DIR / "15_investor_intraday_overnight_mediation.csv", index=False, encoding="utf-8-sig")
    res["t4_monthend"].to_csv(TABLES_DIR / "16_investor_monthend_check.csv", index=False, encoding="utf-8-sig")
    res["t5_regime_flow"].to_csv(TABLES_DIR / "17_investor_regime_flow_stats.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 180)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.float_format", lambda x: f"{x:+.3f}" if abs(x) < 10 else f"{x:+.1f}")

    print("\n=== TEST 1: LAGGED (b1: r_t -> F_{t+1}) vs CONTEMP (b2: r_{t+1} -> F_{t+1}) [unit = % of turnover] ===")
    t1_r = res["t1_lag_contemp"].query("unit == 'ratio_pct'")[
        ["regime", "n", "category_jp", "b1_lag_per_1pct", "t_b1", "b2_contemp_per_1pct", "t_b2", "r2"]
    ]
    print(t1_r.to_string(index=False))

    print("\n=== TEST 2: ASYMMETRY (DOWN vs UP, positive = contrarian) [unit = % of turnover] ===")
    t2_r = res["t2_asymmetry"].query("unit == 'ratio_pct'")[
        ["regime", "category_jp", "lag_rev_dn", "lag_rev_dn_t", "lag_rev_up", "lag_rev_up_t", "same_rev_dn", "same_rev_up"]
    ]
    print(t2_r.to_string(index=False))

    print("\n=== TEST 3: INTRADAY vs OVERNIGHT & REVERSAL MEDIATION / FLOW PREDICTABILITY ===")
    t3_r = res["t3_idon_mediation"][
        ["regime", "category_jp", "g_id_same", "t_g_id", "g_on_same", "t_g_on", "base_rev_id", "ctrl_rev_id", "rev_id_absorbed", "pred_ft_on_rid_next", "t_pred_ft_rid", "post_ann_5d_t"]
    ]
    print(t3_r.to_string(index=False))

    print("\n=== TEST 4: MONTH-END WEEK vs NON-MONTH-END WEEK (H4 REBALANCING CHECK) ===")
    print(res["t4_monthend"].to_string(index=False))

    print("\n=== TEST 5: REGIME FLOW STRUCTURE (SHARE, MEAN, STD, AC1) ===")
    print(res["t5_regime_flow"][["regime", "category_jp", "share_pct_mean", "mean_ratio_pct", "std_ratio_pct", "ac1_ratio", "mean_oku", "std_oku"]].to_string(index=False))

    # Robustness check on TN01 (東証＋名証)
    df_tn = build_weekly_audit_panel(("TN01",))
    res_tn = run_all_tests(df_tn)
    print("\n=== ROBUSTNESS CHECK (TN01: 東証+名証, 2024/8-2026/12, ratio_pct) ===")
    print(
        res_tn["t1_lag_contemp"]
        .query("regime == '2024/8-2026/12' and unit == 'ratio_pct'")[
            ["category_jp", "b1_lag_per_1pct", "t_b1", "b2_contemp_per_1pct", "t_b2"]
        ]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
