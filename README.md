# TOPIXボラティリティの推定頻度間乖離：構造分析

TOPIXの年率ボラティリティが推定頻度（日次・週次・月次）によって乖離する現象について，自己相関構造および方向・時間帯・変動規模別のリバーサル要因を定量分析したプロジェクトです．

## プレゼンテーション資料（全9枚・16:9）

- **PDF版（GitHub上で閲覧可能）**：[output/topix_volatility_deck.pdf](output/topix_volatility_deck.pdf)
- **HTML版（単一ファイル・スライド送り対応）**：[output/topix_volatility_deck.html](output/topix_volatility_deck.html)

## 主な分析結果（主対象期間：2026年1月初〜12月末，242営業日）

1. **推定頻度間のボラティリティ乖離**
   - 2026年通年の年率ボラティリティ（年252営業日換算）は，日次 **22.4%**・週次（5営業日）**18.2%**・月次（21営業日）**14.0%** と推定頻度による差が大きく，2024/8以降この乖離が継続しています．
2. **推定頻度別の自己相関**
   - 負の自己相関（リバーサル）は日次（1〜2営業日後：`-0.12`・`-0.14`）と特に週次（1週後：`-0.31`）に確認されます．一方，月次は1年間では標本数が少なく推定誤差が大きいため，5%水準で有意な負の自己相関は確認されません．
3. **要因分解（方向・時間帯・変動規模）**
   - **方向**：日次・週次とも下落後の方が戻し率はやや大きいものの，総じて下落後・上昇後の双方でリバーサルが生じており，特に週次で戻し率が大きくなっています（下落後 `+36%`・上昇後 `+26%`）．
   - **時間帯**：日次（1〜2営業日後）は日中・夜間で大きな差が見られない一方，週次（翌週）は東京市場の日中での戻し幅（`+21%`）が夜間（`+9%`）を大きく上回っています．
   - **変動規模（Appendix）**：日次・週次とも大幅変動時と通常時で大きな差は見られず，リバーサルは通常時でも生じています．

<p align="center">
  <img src="output/figures_slides/n2_s3_right_vol_by_freq.png" width="46%" alt="推定頻度別ボラティリティ">
  <img src="output/figures_slides/n2_s5_single_3freq_ac.png" width="52%" alt="推定頻度別の自己相関">
</p>

## ディレクトリ構成

```text
.
├── src/
│   ├── config.py                     # 分析パラメータおよびパス定義
│   ├── data_loader.py                # J-Quants SQL Server からのデータ取得
│   ├── metrics.py                    # 日中・夜間リターン分解および監査パネル構築
│   ├── analysis.py                   # 分散分解・レジーム比較・リバーサル統計
│   ├── frequency_analysis.py         # 推定頻度別ボラティリティおよび分散比分析
│   ├── lag_structure_analysis.py     # ラグ別自己相関・分散比寄与分解
│   ├── phase2_two_scale_decomp.py    # 日次・週次2スケールでの要因分解
│   ├── timing_direction_analysis.py  # タイミング・方向別の条件付き分析
│   ├── visualize.py                  # 分析図表生成
│   ├── run_all.py                    # 基本パイプライン一括実行
│   └── build_ppt_slides.py           # 最終9枚スライド（HTML・図表）生成
└── output/
    ├── topix_volatility_deck.pdf     # 最終プレゼンテーション（PDF）
    ├── topix_volatility_deck.html    # 最終プレゼンテーション（HTML）
    ├── figures_slides/               # スライド用図表（8枚）
    ├── figures/                      # 詳細分析図表（12枚）
    └── tables/                       # 集計統計テーブル（CSV）
```

## 実行方法

本プロジェクトは J-Quants API から取得・格納したローカルの SQL Server データベース（`Topix` および `MarketCalendar` テーブル）を参照します．データ規約上，生価格データ（`output/data/`）は本リポジトリに含めていません．

```bash
# DB接続情報（DB_SERVER, DB_NAME, DB_DRIVER）を記載した .env を配置または環境変数で指定
export JQUANTS_DB_ENV_PATH=/path/to/.env

# プロジェクトルート直下からモジュール指定で実行
python -m src.run_all
python -m src.frequency_analysis
python -m src.lag_structure_analysis
python -m src.phase2_two_scale_decomp
python -m src.build_ppt_slides
```
