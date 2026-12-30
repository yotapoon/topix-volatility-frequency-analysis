"""設定および分析パラメータ定義モジュール."""

import os
from pathlib import Path

# パス定義
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

# J-Quants SQL Server 接続用 .env パス（環境変数 JQUANTS_DB_ENV_PATH で上書き可能）
JQUANTS_DB_ENV_PATH = Path(os.getenv("JQUANTS_DB_ENV_PATH", str(PROJECT_ROOT / ".env")))

# 出力先ディレクトリ
OUTPUT_DIR = PROJECT_ROOT / "output"
DATA_DIR = OUTPUT_DIR / "data"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

# 統計・年率化パラメータ
ANNUALIZATION_FACTOR = 252
ROLLING_WINDOWS = [20, 60, 120]

# 大幅変動の統計的閾値定義
EXTREME_ABS_THRESHOLDS = [0.02, 0.03]  # 対数収益率絶対値 2%, 3%
EXTREME_Z_WINDOW = 60  # 前日までのローリング標準偏差窓（先読みバイアス排除）
EXTREME_Z_THRESHOLDS = [2.0, 2.5]  # ローリングzスコア閾値
EXTREME_QUANTILES = [0.05, 0.01]  # 全期間分位点（上下5%, 上下1%）

# 参考レジーム比較用日付（固定区切りに依存しない年次・半期・ローリング推移の補助）
BOJ_SHOCK_REF_START = "2024-08-01"
BOJ_SHOCK_EX_AUG_START = "2024-09-01"
PRE_BOJ_2Y_START = "2022-08-01"
PRE_BOJ_END = "2024-07-31"
TRUMP_SHOCK_REF_START = "2025-04-01"

# 個別イベント・ケーススタディ対象期間
CASE_STUDY_WINDOWS = {
    "boj_shock_2024": ("2024-07-29", "2024-08-19"),
    "trump_shock_2025": ("2025-03-31", "2025-04-21"),
}

# プロット用主要イベント基準日
KEY_EVENT_MARKERS = {
    "BOJ Shock (2024-08-05)": "2024-08-05",
    "Trump Tariff Shock (2025-04-03)": "2025-04-03",
}


def ensure_output_dirs() -> None:
    """出力ディレクトリを作成する."""
    for d in (OUTPUT_DIR, DATA_DIR, TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
