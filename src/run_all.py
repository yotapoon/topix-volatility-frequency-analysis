"""TOPIX Open/Close ボラティリティおよびリバーサル分析パイプライン実行スクリプト.

実行方法（プロジェクトルート直下からモジュール指定）:
    python -m src.run_all
"""

from __future__ import annotations

import os
import sys

# サブディレクトリからの実行時にも絶対インポートが解決されるようプロジェクトルートを動的追加
try:
    _script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _script_dir = os.getcwd()
_project_root = os.path.abspath(os.path.join(_script_dir, ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import pandas as pd

from src.analysis import (
    compute_audit_summary,
    compute_overnight_cap_diagnostics,
    compute_predictive_regressions,
    compute_reversal_tables,
    compute_variance_decomp_tables,
    extract_case_studies_and_top_days,
)
from src.config import DATA_DIR, FIGURES_DIR, OUTPUT_DIR, TABLES_DIR, ensure_output_dirs
from src.data_loader import create_jquants_engine, fetch_topix_with_calendar
from src.metrics import build_audit_panel
from src.visualize import generate_all_figures


def main() -> None:
    """全フェーズ（取得 -> 中間監査パネル生成 -> 統計集計 -> 可視化）を実行する."""
    ensure_output_dirs()

    print("[1/5] Connecting to SQL Server and fetching Topix + MarketCalendar...")
    engine = create_jquants_engine()
    raw_df = fetch_topix_with_calendar(engine)
    print(f"      Fetched {len(raw_df):,} rows ({raw_df['Date'].min().date()} to {raw_df['Date'].max().date()}).")

    print("[2/5] Building auditable Open/Close panel...")
    panel_df = build_audit_panel(raw_df)
    audit_csv_path = DATA_DIR / "topix_openclose_audit.csv"
    panel_df.to_csv(audit_csv_path, index=False, encoding="utf-8-sig")
    print(f"      Saved full audit panel: {audit_csv_path}")

    print("[3/5] Computing variance decomposition, regime tests, reversal stats, and regressions...")
    audit_summary = compute_audit_summary(panel_df)
    var_tables = compute_variance_decomp_tables(panel_df)
    rev_tables = compute_reversal_tables(panel_df)
    reg_df = compute_predictive_regressions(panel_df)
    case_studies = extract_case_studies_and_top_days(panel_df)
    cap_tables = compute_overnight_cap_diagnostics(panel_df)

    table_outputs = {
        "01_audit_summary.csv": audit_summary,
        "02_variance_decomp_overall_and_regime.csv": var_tables["overall_and_regime"],
        "03_variance_decomp_yearly.csv": var_tables["yearly"],
        "04_variance_decomp_halfyear.csv": var_tables["halfyear"],
        "05_regime_variance_tests.csv": var_tables["regime_tests"],
        "06_reversal_by_threshold.csv": rev_tables["by_threshold"],
        "07_reversal_by_regime.csv": rev_tables["by_regime"],
        "08_reversal_by_prior_driver.csv": rev_tables["by_prior_driver"],
        "09_predictive_regressions.csv": reg_df,
        "10_case_study_boj_shock_2024.csv": case_studies["boj_shock_2024"],
        "11_case_study_trump_shock_2025.csv": case_studies["trump_shock_2025"],
        "12_top_extreme_days.csv": case_studies["top_extreme_days"],
        "13_overnight_cap_distribution.csv": cap_tables["cap_distribution"],
        "14_noncapped_regime_comparison.csv": cap_tables["noncapped_regime"],
    }
    for fname, tbl in table_outputs.items():
        tbl.to_csv(TABLES_DIR / fname, index=False, encoding="utf-8-sig")
    print(f"      Saved {len(table_outputs)} summary tables in: {TABLES_DIR}")

    print("[4/5] Generating figures...")
    fig_paths = generate_all_figures(panel_df, var_tables, rev_tables, case_studies, cap_tables, FIGURES_DIR)
    print(f"      Saved {len(fig_paths)} figures in: {FIGURES_DIR}")

    print("[5/5] Summary snapshot:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 180)

    print("\n--- Audit Summary ---")
    print(audit_summary.to_string(index=False))

    print("\n--- Overall & Reference Regime Variance Decomposition ---")
    cols_v = [
        "group",
        "n_obs",
        "vol_cc_ann",
        "vol_on_ann",
        "vol_id_ann",
        "var_share_on",
        "var_share_id",
        "var_share_cov2",
        "indep_var_share_on",
        "corr_on_id",
    ]
    print(var_tables["overall_and_regime"][cols_v].to_string(index=False))

    print("\n--- Reversal by Statistical Threshold (Key Rows) ---")
    cols_r = [
        "group",
        "subset",
        "n_obs",
        "mean_rev_cc",
        "mean_rev_on",
        "mean_rev_id",
        "t_stat_rev_on",
        "t_stat_rev_id",
        "rev_hit_rate_on",
        "rev_hit_rate_id",
    ]
    print(rev_tables["by_threshold"][cols_r].to_string(index=False))

    # コンソール実行完了マーカー
    summary_txt = OUTPUT_DIR / "run_completed.txt"
    summary_txt.write_text(
        f"Completed successfully. Rows={len(panel_df)}, Tables={len(table_outputs)}, Figures={len(fig_paths)}\n",
        encoding="utf-8",
    )
    print(f"\nPipeline finished. All outputs written under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
