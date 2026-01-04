import json
import os
import tempfile
from pathlib import Path
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
st.set_page_config(page_title="A病院 受付数・待ち人数・待ち時間 予測", layout="wide")

ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
HOLIDAY_CSV = DATA_DIR / "syukujitsu.csv"

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_holiday_set(csv_path: Path) -> set:
    """
    CSV: date,name もしくは date のみでもOK
    date は YYYY-MM-DD
    """
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    if "date" not in df.columns:
        # 1列だけの場合も許容
        df.columns = ["date"] + list(df.columns[1:])
    s = set(pd.to_datetime(df["date"], errors="coerce").dropna().dt.date.tolist())
    return s

HOLIDAYS = load_holiday_set(HOLIDAY_CSV)

def is_holiday_jp(d: date) -> bool:
    # 土日 or 祝日CSV or 年末年始(12/29-1/3)
    if d.weekday() >= 5:
        return True
    if d in HOLIDAYS:
        return True
    if (d.month == 12 and d.day >= 29) or (d.month == 1 and d.day <= 3):
        return True
    return False

def _write_uploaded_to_tmp(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".bin"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    p = Path(tmp_path)
    p.write_bytes(uploaded_file.getbuffer())
    return p

def _load_json_list(path: Path) -> list:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _load_cols_from_uploaded(uploaded_file) -> list:
    tmp = _write_uploaded_to_tmp(uploaded_file)
    cols = _load_json_list(tmp)
    try:
        tmp.unlink(missing_ok=True)
    except Exception:
        pass
    return cols

def _load_booster(path: Path) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster

def _load_booster_from_uploaded(uploaded_file) -> xgb.Booster:
    tmp = _write_uploaded_to_tmp(uploaded_file)
    booster = _load_booster(tmp)
    try:
        tmp.unlink(missing_ok=True)
    except Exception:
        pass
    return booster

def _predict_one(booster: xgb.Booster, X: pd.DataFrame) -> float:
    dmat = xgb.DMatrix(X)
    pred = booster.predict(dmat)
    # pred is np.ndarray shape (1,)
    return float(pred[0])

def _empty_row(cols: list) -> pd.DataFrame:
    df = pd.DataFrame(np.zeros((1, len(cols))), columns=cols)
    return df

# ------------------------------------------------------------
# Sidebar: model loading
# ------------------------------------------------------------
st.sidebar.title("モデルファイル")
st.sidebar.caption("Streamlit Cloud ではモデルをリポジトリに置くか、ここからアップロードしてください。")

def _path_or_none(p: Path) -> Path | None:
    return p if p.exists() else None

def _first_existing(paths: list[Path]) -> Path | None:
    """Return first existing path, else None."""
    for p in paths:
        if p is not None and p.exists():
            return p
    return None


default_count_model = _first_existing([DEFAULT_MODELS_DIR / "model_A_timeseries_FULL.json", DEFAULT_MODELS_DIR / "model_A_timeseries.json"])
default_count_cols  = _first_existing([DEFAULT_MODELS_DIR / "columns_A_timeseries_FULL.json", DEFAULT_MODELS_DIR / "columns_A_timeseries.json"])
default_wait_model  = _first_existing([DEFAULT_MODELS_DIR / "model_A_waittime_30min_FULL.json", DEFAULT_MODELS_DIR / "model_A_waittime_30min.json"])
default_queue_model = _first_existing([DEFAULT_MODELS_DIR / "model_A_queue_30min_FULL.json", DEFAULT_MODELS_DIR / "model_A_queue_30min.json"])
default_multi_cols  = _first_existing([DEFAULT_MODELS_DIR / "columns_A_multi_30min_FULL.json", DEFAULT_MODELS_DIR / "columns_A_multi_30min.json"])

use_defaults = st.sidebar.checkbox("models/ フォルダの既定ファイルを使う（存在する場合）", value=True)

upl_count_model = st.sidebar.file_uploader("① 受付数モデル（JSON）", type=["json"])
upl_count_cols  = st.sidebar.file_uploader("② 受付数カラム（JSON）", type=["json"])
upl_wait_model  = st.sidebar.file_uploader("③ 待ち時間モデル（JSON）", type=["json"])
upl_queue_model = st.sidebar.file_uploader("④ 待ち人数モデル（JSON）", type=["json"])
upl_multi_cols  = st.sidebar.file_uploader("⑤ 待ち時間/待ち人数カラム（JSON）", type=["json"])

@st.cache_resource(show_spinner=True)
def load_models_and_columns(use_defaults: bool,
                            upl_count_model, upl_count_cols,
                            upl_wait_model, upl_queue_model, upl_multi_cols):
    # ---- load boosters ----
    if use_defaults and default_count_model and not upl_count_model:
        count_booster = _load_booster(default_count_model)
    elif upl_count_model:
        count_booster = _load_booster_from_uploaded(upl_count_model)
    else:
        count_booster = None

    if use_defaults and default_wait_model and not upl_wait_model:
        wait_booster = _load_booster(default_wait_model)
    elif upl_wait_model:
        wait_booster = _load_booster_from_uploaded(upl_wait_model)
    else:
        wait_booster = None

    if use_defaults and default_queue_model and not upl_queue_model:
        queue_booster = _load_booster(default_queue_model)
    elif upl_queue_model:
        queue_booster = _load_booster_from_uploaded(upl_queue_model)
    else:
        queue_booster = None

    # ---- load columns ----
    if use_defaults and default_count_cols and not upl_count_cols:
        count_cols = _load_json_list(default_count_cols)
    elif upl_count_cols:
        count_cols = _load_cols_from_uploaded(upl_count_cols)
    else:
        count_cols = None

    if use_defaults and default_multi_cols and not upl_multi_cols:
        multi_cols = _load_json_list(default_multi_cols)
    elif upl_multi_cols:
        multi_cols = _load_cols_from_uploaded(upl_multi_cols)
    else:
        multi_cols = None

    return count_booster, count_cols, wait_booster, queue_booster, multi_cols

count_booster, count_cols, wait_booster, queue_booster, multi_cols = load_models_and_columns(
    use_defaults,
    upl_count_model, upl_count_cols,
    upl_wait_model, upl_queue_model, upl_multi_cols
)

missing = []
if count_booster is None: missing.append("受付数モデル")
if wait_booster is None: missing.append("待ち時間モデル")
if queue_booster is None: missing.append("待ち人数モデル")
if count_cols is None: missing.append("受付数カラムJSON")
if multi_cols is None: missing.append("待ち/人数カラムJSON")

if missing:
    st.warning("以下が未設定です： " + " / ".join(missing))
    st.stop()

# ------------------------------------------------------------
# Main UI
# ------------------------------------------------------------
st.title("🏥 A病院 受付数・待ち人数・待ち時間 予測（Streamlit Cloud）")
st.caption("※ 30分刻み（08:00〜18:00）。祝日判定は data/syukujitsu.csv + 土日 + 12/29-1/3。")

colA, colB, colC = st.columns([1, 1, 1])

with colA:
    target_date = st.date_input("予測対象日", value=date.today() + timedelta(days=1))
with colB:
    total_patients = st.number_input("延べ外来患者数（total_outpatient_count）", min_value=0, value=1200, step=10)
with colC:
    weather = st.selectbox("天気（影響が小さい場合は無視してOK）", ["晴", "曇", "雨", "雪", "快晴", "薄曇"], index=0)

run = st.button("予測を実行", type="primary")

def build_time_slots(d: date) -> pd.DatetimeIndex:
    start = pd.Timestamp(d).replace(hour=8, minute=0, second=0)
    end = pd.Timestamp(d).replace(hour=18, minute=0, second=0)
    return pd.date_range(start=start, end=end, freq="30min")

def set_common_features(df: pd.DataFrame, ts: pd.Timestamp, d: date, is_prev_holiday: bool, total_patients: int, weather: str, cols: list):
    # 時間
    if "hour" in cols: df.loc[0, "hour"] = ts.hour
    if "minute" in cols: df.loc[0, "minute"] = ts.minute

    # 日付由来
    if "月" in cols: df.loc[0, "月"] = ts.month
    if "週回数" in cols: df.loc[0, "週回数"] = (ts.day - 1) // 7 + 1
    if "前日祝日フラグ" in cols: df.loc[0, "前日祝日フラグ"] = int(is_prev_holiday)

    # 外来患者数
    if "total_outpatient_count" in cols: df.loc[0, "total_outpatient_count"] = int(total_patients)

    # 祝日
    if "is_holiday" in cols: df.loc[0, "is_holiday"] = int(is_holiday_jp(d))

    # 天気
    if "雨フラグ" in cols: df.loc[0, "雨フラグ"] = 1 if "雨" in weather else 0
    if "雪フラグ" in cols: df.loc[0, "雪フラグ"] = 1 if "雪" in weather else 0

    # ダミー列: 天気カテゴリ / dayofweek
    wc = f"天気カテゴリ_{weather[0]}"
    if wc in cols: df.loc[0, wc] = 1

    dow = ts.dayofweek
    dc = f"dayofweek_{dow}"
    if dc in cols: df.loc[0, dc] = 1

    return df

if run:
    d = target_date
    prev_d = d - timedelta(days=1)
    is_prev_holiday = is_holiday_jp(prev_d)

    slots = build_time_slots(d)

    results = []
    lags = {"lag_30min": 0.0, "lag_60min": 0.0, "lag_90min": 0.0}
    queue_at_start = 0

    with st.spinner("予測中..."):
        for ts in slots:
            # ------- (1) 受付数 -------
            Xc = _empty_row(count_cols)

            # first/second slot flags (列が存在する場合のみ)
            if "is_first_slot" in count_cols:
                Xc.loc[0, "is_first_slot"] = 1 if (ts.hour == 8 and ts.minute == 0) else 0
            if "is_second_slot" in count_cols:
                Xc.loc[0, "is_second_slot"] = 1 if (ts.hour == 8 and ts.minute == 30) else 0

            Xc = set_common_features(Xc, ts, d, is_prev_holiday, total_patients, weather, count_cols)

            # lag / rolling
            rolling_mean = (lags["lag_30min"] + lags["lag_60min"]) / 2.0
            for k, v in lags.items():
                if k in count_cols:
                    Xc.loc[0, k] = float(v)
            if "rolling_mean_60min" in count_cols:
                Xc.loc[0, "rolling_mean_60min"] = float(rolling_mean)

            pred_reception = max(0, int(round(_predict_one(count_booster, Xc[count_cols]))))

            # ------- (2) 待ち人数 & 待ち時間 -------
            Xm = _empty_row(multi_cols)
            if "reception_count" in multi_cols:
                Xm.loc[0, "reception_count"] = pred_reception
            if "queue_at_start_of_slot" in multi_cols:
                Xm.loc[0, "queue_at_start_of_slot"] = int(queue_at_start)

            Xm = set_common_features(Xm, ts, d, is_prev_holiday, total_patients, weather, multi_cols)

            pred_queue = max(0, int(round(_predict_one(queue_booster, Xm[multi_cols]))))
            pred_wait  = max(0, int(round(_predict_one(wait_booster, Xm[multi_cols]))))

            results.append({
                "時間帯": ts.strftime("%H:%M"),
                "予測受付数": pred_reception,
                "予測待ち人数(人)": pred_queue,
                "予測平均待ち時間(分)": pred_wait
            })

            # update state
            lags = {"lag_30min": float(pred_reception), "lag_60min": float(lags["lag_30min"]), "lag_90min": float(lags["lag_60min"])}
            queue_at_start = pred_queue

    df = pd.DataFrame(results)

    st.subheader(f"予測結果：{pd.Timestamp(d).strftime('%Y-%m-%d')}")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.dataframe(df, use_container_width=True, hide_index=True)
        csv = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("CSVをダウンロード", data=csv, file_name=f"A_pred_{d}.csv", mime="text/csv")
    with c2:
        st.bar_chart(df.set_index("時間帯")[["予測待ち人数(人)"]])
        st.line_chart(df.set_index("時間帯")[["予測平均待ち時間(分)"]])

    st.info("モデルファイルが未登録の場合は、サイドバーから5ファイルをアップロードしてください。")
