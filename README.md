# A病院 受付数・待ち人数・待ち時間 予測（Streamlit Cloud）

## 使い方（重要）
Streamlit Cloud では、**モデルファイルがリポジトリに無い**と読み込みできません。  
このリポジトリは次の2通りに対応しています。

### A) models/ にモデルを置く（推奨）
以下の5ファイルを `models/` に追加して GitHub にpushしてください。

- `model_A_timeseries_FULL.json`（受付数モデル）
- `columns_A_timeseries_FULL.json`（受付数モデルのカラム）
- `model_A_waittime_30min_FULL.json`（待ち時間モデル）
- `model_A_queue_30min_FULL.json`（待ち人数モデル）
- `columns_A_multi_30min_FULL.json`（待ち時間・待ち人数モデルのカラム）

### B) アプリのサイドバーからアップロードする
上の5ファイルをサイドバーからアップロードして実行できます（セッション中のみ）。

## 祝日判定
`data/syukujitsu.csv`（date列: YYYY-MM-DD）+ 土日 + 12/29-1/3 を祝日扱いします。

## 開発
ローカル実行:
```bash
pip install -r requirements.txt
streamlit run app.py
```
