# TOPIXボラティリティの推定頻度間乖離：構造分析

TOPIXの年率ボラティリティが推定頻度（日次・週次・月次）によって乖離する現象について，自己相関構造・方向×時間帯別の要因分解，および東証「投資部門別売買状況」を用いた投資主体別の需給分析を行ったプロジェクトです．

## プレゼンテーション資料（全11枚・16:9）

- **PDF版（GitHub上で閲覧可能）**：[output/topix_volatility_deck.pdf](output/topix_volatility_deck.pdf)
- **HTML版（単一ファイル・スライド送り対応）**：[output/topix_volatility_deck.html](output/topix_volatility_deck.html)

## 主な分析結果（主対象期間：2026年1月初〜12月末，242営業日）

1. **推定頻度間のボラティリティ乖離**
   - 2026年通年の年率ボラティリティ（年252営業日換算）は，日次 **22.4%**・週次（5営業日）**18.2%**・月次（21営業日）**14.0%** と推定頻度による差が大きく，2024/8以降この乖離が継続しています．
2. **推定頻度別の自己相関**
   - 負の自己相関（リバーサル）は日次（1〜2営業日後：`-0.12`・`-0.14`）と特に週次（1週後：`-0.31`）に確認されます．一方，月次は1年間では標本数が少なく推定誤差が大きいため，5%水準で有意な負の自己相関は確認されません．
3. **要因分解（方向 × 時間帯・変動規模）**
   - **方向 × 時間帯**：1%変動あたりの戻し幅（`±1標準誤差`）で見ると，日次（1営業日後）は下落後の夜間（`+0.11%`，5%水準で有意）を中心に日中・夜間で分散して戻る一方，週次（翌週）は下落後・上昇後の双方で日中市場の戻し幅（下落後 `+0.25%`・上昇後 `+0.18%`，いずれも5%水準で有意）が夜間（`+0.11%`・`+0.08%`）を大きく上回っています．
   - **変動規模（Appendix）**：日次・週次とも大幅変動時と通常時で大きな差は見られず，リバーサルは通常時でも生じています．
4. **投資主体別の需給動向（東証一部・プライム，2015/5〜2026/12，直近52週・売買代金比）**
   - **恒常的な売買水準**：事業法人の継続的な買い越しが市場を下支えする一方，信託銀行は2023年以降おおむね売り越し基調で推移しています．
   - **当週の株価変動に対する反応**：全期間を通じて個人が逆張り，海外投資家と自己（証券自己売買）が順張りで反応する構造が継続しています．
   - **前週の株価変動に対する反応**：信託銀行は継続的に逆張りで反応する一方，2024/8以降は自己の順張り反応が大きく低下（個人の前週変動への反応も消失）しており，国内の逆張り需給が相殺されにくい構造へ変化しています．

<p align="center">
  <img src="output/figures_slides/n2_s3_right_vol_by_freq.png" width="46%" alt="推定頻度別ボラティリティ">
  <img src="output/figures_slides/n2_s5_single_3freq_ac.png" width="52%" alt="推定頻度別の自己相関">
</p>
<p align="center">
  <img src="output/figures_slides/n2_s6_single_dir_time.png" width="49%" alt="方向×時間帯別の1%変動あたり戻し幅">
  <img src="output/figures_slides/n2_s9_inv_prev.png" width="49%" alt="前週のTOPIX変動に対する翌週の買越比率変化">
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
│   ├── investor_flow_verification.py # 投資部門別売買動向による需給検証
│   ├── visualize.py                  # 分析図表生成
│   ├── run_all.py                    # 基本パイプライン一括実行
│   └── build_ppt_slides.py           # 最終11枚スライド（HTML・図表）生成
└── output/
    ├── topix_volatility_deck.pdf     # 最終プレゼンテーション（PDF）
    ├── topix_volatility_deck.html    # 最終プレゼンテーション（HTML）
    ├── figures_slides/               # スライド用図表（10枚）
    ├── figures/                      # 詳細分析図表（12枚）
    └── tables/                       # 集計統計テーブル（CSV）
```

## 実行方法

本プロジェクトは J-Quants API から取得・格納したローカルの SQL Server データベース（`Topix`，`MarketCalendar`，`TradesByInvestor` テーブル）を参照します．データ規約上，生価格データおよび週次監査データ（`output/data/`）は本リポジトリに含めていません．

```bash
# DB接続情報（DB_SERVER, DB_NAME, DB_DRIVER）を記載した .env を配置または環境変数で指定
export JQUANTS_DB_ENV_PATH=/path/to/.env

# プロジェクトルート直下からモジュール指定で実行
python -m src.run_all
python -m src.frequency_analysis
python -m src.lag_structure_analysis
python -m src.phase2_two_scale_decomp
python -m src.investor_flow_verification
python -m src.build_ppt_slides
```
