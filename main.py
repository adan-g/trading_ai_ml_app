import os
import json
import asyncio
import secrets
from decimal import Decimal, InvalidOperation
import pickle
from datetime import datetime
from typing import Dict, Any

import pandas as pd
import requests
from fastapi import FastAPI, Request, HTTPException
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder


# ====================================================
# CONFIG
# ====================================================

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "my_secret_123")

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

TABLE_NAME = "signals"


# NEW signals_ETH webhook: this is separate from the legacy "signals" table.
# created_at is intentionally NOT sent; Supabase supplies it automatically.
ETH_TABLE_NAME = "signals_ETH"
ETH_FIELDS = (
    "id_trade", "symbol", "timeframe", "side", "signal_type",
    "entry_price", "stop_loss", "take_profit", "risk_reward",
    "sweep_30m_found", "sweep_30m_bars_ago", "sweep_30m_level",
    "sweep_30m_distance_pct", "sweep_30m_distance_atr",
    "sweep_1h_found", "sweep_1h_bars_ago", "sweep_1h_level",
    "sweep_1h_distance_pct", "sweep_1h_distance_atr",
    "sweep_4h_found", "sweep_4h_bars_ago", "sweep_4h_level",
    "sweep_4h_distance_pct", "sweep_4h_distance_atr",
)
ETH_BOOLEAN_FIELDS = {"sweep_30m_found", "sweep_1h_found", "sweep_4h_found"}
ETH_INTEGER_FIELDS = {"sweep_30m_bars_ago", "sweep_1h_bars_ago", "sweep_4h_bars_ago"}
ETH_NUMERIC_FIELDS = {
    "entry_price", "stop_loss", "take_profit", "risk_reward",
    "sweep_30m_level", "sweep_30m_distance_pct", "sweep_30m_distance_atr",
    "sweep_1h_level", "sweep_1h_distance_pct", "sweep_1h_distance_atr",
    "sweep_4h_level", "sweep_4h_distance_pct", "sweep_4h_distance_atr",
}


def clean_eth_entry_signal(signal: Dict[str, Any]) -> Dict[str, Any]:
    """Accept exactly the 24 signals_ETH columns and validate their SQL types."""
    missing = [field for field in ETH_FIELDS if field not in signal]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing fields: {', '.join(missing)}")

    payload = {}
    for field in ETH_FIELDS:
        value = signal[field]
        if value is None or value == "":
            payload[field] = None
            continue

        if field in ETH_BOOLEAN_FIELDS:
            if isinstance(value, bool):
                payload[field] = value
            elif isinstance(value, str) and value.strip().lower() in ("true", "false"):
                payload[field] = value.strip().lower() == "true"
            else:
                raise HTTPException(status_code=422, detail=f"Invalid boolean: {field}")
        elif field in ETH_INTEGER_FIELDS or field in ETH_NUMERIC_FIELDS:
            try:
                if isinstance(value, bool):
                    raise ValueError("Boolean is not numeric")
                number = Decimal(str(value))
                if not number.is_finite():
                    raise ValueError("Non-finite number")
                if field in ETH_INTEGER_FIELDS:
                    if number != number.to_integral_value():
                        raise ValueError("Not an integer")
                    payload[field] = int(number)
                else:
                    # Send a JSON number, not an empty string, for SQL NUMERIC.
                    payload[field] = float(number)
            except (InvalidOperation, ValueError, OverflowError):
                raise HTTPException(status_code=422, detail=f"Invalid number: {field}")
        else:
            payload[field] = str(value).strip()

    if payload["signal_type"] != "ENTRY":
        raise HTTPException(status_code=422, detail="Only ENTRY messages are accepted")
    if payload["side"] not in ("LONG", "SHORT"):
        raise HTTPException(status_code=422, detail="side must be LONG or SHORT")
    for required in ("id_trade", "symbol", "timeframe", "entry_price", "risk_reward"):
        if payload[required] is None or payload[required] == "":
            raise HTTPException(status_code=422, detail=f"Missing required value: {required}")
    for required in ETH_BOOLEAN_FIELDS:
        if payload[required] is None:
            raise HTTPException(status_code=422, detail=f"Missing required boolean: {required}")
    return payload

MODEL_FILE = "/var/data/random_forest_model.pkl"
ENCODERS_FILE = "/var/data/label_encoders.pkl"

MODEL_VERSION = "random_forest_v2"

ML_THRESHOLD = float(os.getenv("ML_THRESHOLD", "0.60"))

app = FastAPI(title="Trading ML Filter")


# ====================================================
# FEATURES USED BY RANDOM FOREST
# ====================================================

FEATURE_COLUMNS = [
    "side",
    "timeframe",
    "risk_reward",
    "fast_ema",
    "slow_ema",
    "ema_distance",
    "ema_distance_atr",
    "atr",
    "rsi",
    "rsi_zone",
    "rsi_above_50",
    "rsi_slope",
    "candle_body",
    "upper_wick",
    "lower_wick",
    "touching_bsl",
    "touching_ssl",
    "closest_bsl_distance_atr",
    "closest_ssl_distance_atr",
    "closest_4h_bsl_distance_atr",
    "closest_4h_ssl_distance_atr",
    "closest_zone_type",
    "closest_zone_age",
    "active_bsl_count",
    "active_ssl_count",
    "session",
    "day_of_week",
    "hour",
    "trend_1h",
    "trend_4h",
]


CATEGORICAL_COLUMNS = [
    "side",
    "timeframe",
    "rsi_zone",
    "rsi_above_50",
    "touching_bsl",
    "touching_ssl",
    "closest_zone_type",
    "session",
    "day_of_week",
    "trend_1h",
    "trend_4h",
]


NUMERIC_COLUMNS = [
    "risk_reward",
    "fast_ema",
    "slow_ema",
    "ema_distance",
    "ema_distance_atr",
    "atr",
    "rsi",
    "rsi_slope",
    "candle_body",
    "upper_wick",
    "lower_wick",
    "closest_bsl_distance_atr",
    "closest_ssl_distance_atr",
    "closest_4h_bsl_distance_atr",
    "closest_4h_ssl_distance_atr",
    "closest_zone_age",
    "active_bsl_count",
    "active_ssl_count",
    "hour",
]


DISTANCE_COLUMNS = [
    "closest_bsl_distance_atr",
    "closest_ssl_distance_atr",
    "closest_4h_bsl_distance_atr",
    "closest_4h_ssl_distance_atr",
]


# ====================================================
# SUPABASE HELPERS
# ====================================================

def supabase_headers():
    return {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }


def clean_signal_for_supabase(signal: Dict[str, Any]):
    cleaned = signal.copy()

    # Do not save secret in Supabase
    cleaned.pop("secret", None)

    # Add received time
    if not cleaned.get("received_time"):
        cleaned["received_time"] = datetime.utcnow().isoformat()

    # Convert empty strings to None
    for key, value in list(cleaned.items()):
        if value == "":
            cleaned[key] = None

    return cleaned


def get_completed_signals():
    url = f"{SUPABASE_URL}/rest/v1/{TABLE_NAME}"

    params = {
        "select": "*",
        "order": "date_time.desc",
        "limit": "5000",
    }

    response = requests.get(
        url,
        headers=supabase_headers(),
        params=params,
    )

    if response.status_code not in [200, 201]:
        raise Exception(
            f"Supabase error: {response.status_code} - {response.text}"
        )

    rows = response.json()

    completed_rows = []

    for row in rows:
        result = str(row.get("result", "")).strip().upper()

        if result in ["WIN", "LOSS"]:
            row["result"] = result
            completed_rows.append(row)

    return completed_rows


def insert_raw_signal(signal: Dict[str, Any]):
    clean_signal = clean_signal_for_supabase(signal)

    url = f"{SUPABASE_URL}/rest/v1/{TABLE_NAME}"

    response = requests.post(
        url,
        headers={
            **supabase_headers(),
            "Prefer": "return=minimal",
        },
        data=json.dumps(clean_signal),
    )

    return response.status_code, response.text


def update_signal_result(id_trade: str, signal: Dict[str, Any]):
    id_trade = str(id_trade).strip()

    url = f"{SUPABASE_URL}/rest/v1/{TABLE_NAME}"

    params = {
        "id_trade": f"eq.{id_trade}",
        "select": (
            "id,id_trade,signal_type,result,r_result,"
            "candles_to_result,reached_2r,candles_to_2r,"
            "max_r_before_sl,updated_at"
        ),
    }

    payload = {
        "signal_type": "ENTRY + RESULT",
        "result": signal.get("result"),
        "r_result": signal.get("r_result"),
        "candles_to_result": signal.get("candles_to_result"),
        "tracking_target_2r": signal.get("tracking_target_2r"),
        "target_price_2r": signal.get("target_price_2r"),
        "reached_2r": signal.get("reached_2r"),
        "candles_to_2r": signal.get("candles_to_2r"),
        "max_r_before_sl": signal.get("max_r_before_sl"),
        "updated_at": datetime.utcnow().isoformat(),
    }

    payload = {
        key: None if value == "" else value
        for key, value in payload.items()
    }

    if payload.get("result") is not None:
        payload["result"] = (
            str(payload["result"]).strip().upper()
        )

    if payload.get("reached_2r") is not None:
        payload["reached_2r"] = (
            str(payload["reached_2r"]).strip().upper()
        )

    print("RESULT UPDATE ID_TRADE:", id_trade)
    print("RESULT UPDATE PAYLOAD:", payload)

    response = requests.patch(
        url,
        headers={
            **supabase_headers(),
            "Prefer": "return=representation",
        },
        params=params,
        data=json.dumps(payload),
    )

    print("RESULT UPDATE RAW STATUS:", response.status_code)
    print("RESULT UPDATE RAW RESPONSE:", response.text)

    return response.status_code, response.text


# ====================================================
# DATA CLEANING
# ====================================================

def clean_dataframe(df: pd.DataFrame):
    df = df.copy()

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = None

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if col in DISTANCE_COLUMNS:
            df[col] = df[col].fillna(-1.0)
        else:
            df[col] = df[col].fillna(0)

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).fillna("UNKNOWN")

        df[col] = df[col].replace(
            ["", "None", "nan", "NaN"],
            "UNKNOWN",
        )

    return df


def train_encoders(df: pd.DataFrame):
    encoders = {}

    for col in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()

        df[col] = encoder.fit_transform(
            df[col].astype(str)
        )

        encoders[col] = encoder

    return df, encoders


def apply_encoders_to_signal(
    df: pd.DataFrame,
    encoders: Dict[str, LabelEncoder],
):
    df = df.copy()

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(str).fillna("UNKNOWN")

        df[col] = df[col].replace(
            ["", "None", "nan", "NaN"],
            "UNKNOWN",
        )

        encoder = encoders[col]

        known_classes = set(
            encoder.classes_
        )

        df[col] = df[col].apply(
            lambda x: (
                x
                if x in known_classes
                else encoder.classes_[0]
            )
        )

        df[col] = encoder.transform(
            df[col].astype(str)
        )

    return df


def prepare_single_signal(
    signal: Dict[str, Any],
    encoders: Dict[str, LabelEncoder],
):
    df = pd.DataFrame([signal])

    df = clean_dataframe(df)

    df = apply_encoders_to_signal(
        df,
        encoders,
    )

    return df[FEATURE_COLUMNS]


# ====================================================
# MODEL HELPERS
# ====================================================

def save_model(model, encoders):
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)

    with open(ENCODERS_FILE, "wb") as f:
        pickle.dump(encoders, f)


def load_model():
    if (
        not os.path.exists(MODEL_FILE)
        or not os.path.exists(ENCODERS_FILE)
    ):
        return None, None

    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)

    with open(ENCODERS_FILE, "rb") as f:
        encoders = pickle.load(f)

    return model, encoders


# ====================================================
# TELEGRAM
# ====================================================

def send_telegram_message(message: str):
    if (
        not TELEGRAM_BOT_TOKEN
        or not TELEGRAM_CHAT_ID
    ):
        return {
            "status": "error",
            "message": (
                "TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID "
                "missing in Render environment variables."
            ),
        }

    url = (
        f"https://api.telegram.org/"
        f"bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    )

    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
    }

    response = requests.post(
        url,
        json=payload,
        timeout=10,
    )

    return {
        "status": (
            "sent"
            if response.status_code == 200
            else "error"
        ),
        "telegram_status_code": response.status_code,
        "telegram_response": response.text,
    }


def send_telegram_alert(
    signal: Dict[str, Any],
    probability: float,
    decision: str,
):
    symbol = signal.get("symbol", "")
    side = signal.get("side", "")
    timeframe = signal.get("timeframe", "")
    entry = signal.get("entry_price", "")
    stop = signal.get("stop_loss", "")
    tp = signal.get("take_profit", "")
    trend_1h = signal.get("trend_1h", "")
    trend_4h = signal.get("trend_4h", "")
    id_trade = signal.get("id_trade", "")

    message = f"""
🚨 <b>ML FILTER PASSED</b>

<b>Symbol:</b> {symbol}
<b>Side:</b> {side}
<b>Timeframe:</b> {timeframe}

<b>Entry:</b> {entry}
<b>Stop Loss:</b> {stop}
<b>Take Profit:</b> {tp}

<b>Trend 1H:</b> {trend_1h}
<b>Trend 4H:</b> {trend_4h}

<b>Random Forest Probability:</b> {round(probability * 100, 2)}%
<b>Decision:</b> {decision}

<b>ID Trade:</b> {id_trade}
"""

    return send_telegram_message(message)


# ====================================================
# ROUTES
# ====================================================

@app.get("/test-telegram")
def test_telegram():
    message = "✅ Telegram test from Render ML app."

    return send_telegram_message(message)


@app.get("/")
def home():
    return {
        "status": "online",
        "app": "Trading ML Filter",
        "model": "Random Forest",
        "routes": {
            "train": "/train",
            "webhook": "/webhook",
            "health": "/health",
            "test_telegram": "/test-telegram",
            "test_supabase": "/test-supabase",
            "debug_counts": "/debug-counts",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "ok"
    }


@app.api_route(
    "/train",
    methods=["GET", "POST"],
)
def train_model():
    rows = get_completed_signals()

    if len(rows) < 5:
        return {
            "status": "not_enough_data",
            "message": (
                "Need at least 5 completed trades "
                "to train."
            ),
            "rows_found": len(rows),
        }

    df = pd.DataFrame(rows)

    df["result"] = (
        df["result"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    df = df[
        df["result"].isin(
            ["WIN", "LOSS"]
        )
    ]

    if len(df) < 5:
        return {
            "status": "not_enough_data",
            "message": (
                "Need at least 5 WIN/LOSS trades."
            ),
            "rows_found": len(df),
        }

    df = clean_dataframe(df)

    df["target"] = df["result"].apply(
        lambda x: 1 if x == "WIN" else 0
    )

    df, encoders = train_encoders(df)

    X = df[FEATURE_COLUMNS]
    y = df["target"]

    if len(y.unique()) < 2:
        return {
            "status": "not_enough_classes",
            "message": (
                "Need both WIN and LOSS trades "
                "to train."
            ),
            "rows_found": len(df),
        }

    if len(df) >= 20:
        (
            X_train,
            X_test,
            y_train,
            y_test,
        ) = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y,
        )

    else:
        X_train = X
        X_test = X
        y_train = y
        y_test = y

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        random_state=42,
        class_weight="balanced",
    )

    model.fit(
        X_train,
        y_train,
    )

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    save_model(
        model,
        encoders,
    )

    feature_importance = sorted(
        zip(
            FEATURE_COLUMNS,
            model.feature_importances_,
        ),
        key=lambda x: x[1],
        reverse=True,
    )

    return {
    "status": "trained",
    "model_version": MODEL_VERSION,
    "rows_used": len(df),
    "accuracy": round(float(accuracy), 4),
    "win_count": int((df["target"] == 1).sum()),
    "loss_count": int((df["target"] == 0).sum()),
    "top_features": [
        {
            "feature": feature,
            "importance": round(float(importance), 4)
        }
        for feature, importance in feature_importance[:10]
    ],
}


@app.post("/webhook")
async def tradingview_webhook(request: Request):


    # Temporary webhook diagnostic
    raw_body = await request.body()
    body_text = raw_body.decode("utf-8", errors="replace")

    # Hide the webhook secret in logs
    safe_body = body_text.replace(
        WEBHOOK_SECRET, "***"
    ) if WEBHOOK_SECRET else body_text

    print("WEBHOOK ACTUAL MESSAGE:", repr(safe_body))

    """TradingView ENTRY -> exact 24 fields -> signals_ETH only.

    Does not call the previous ML model, Telegram, RESULT updater or
    old signals table. It does not submit created_at.
    """
    # Minimal diagnostic only: do NOT log the raw body or the webhook secret.
    print(
        "ETH WEBHOOK RECEIVED:",
        "content_type=", request.headers.get("content-type", "<missing>"),
        "body_bytes=", len(await request.body()),
    )
    try:
        signal = await request.json()
    except (ValueError, UnicodeDecodeError) as exc:
        print(
            "ETH WEBHOOK INVALID JSON:",
            "error_type=", type(exc).__name__,
            "reason=", getattr(exc, "msg", "Cannot decode JSON"),
            "line=", getattr(exc, "lineno", None),
            "column=", getattr(exc, "colno", None),
        )
        raise HTTPException(status_code=400, detail="Invalid JSON")

    if not isinstance(signal, dict):
        print("ETH WEBHOOK NON-OBJECT JSON TYPE:", type(signal).__name__)
        raise HTTPException(status_code=400, detail="JSON body must be an object")

    # Auth is checked before any database write. Never log or return the secret.
    provided_secret = signal.get("secret")
    if not isinstance(provided_secret, str) or not secrets.compare_digest(
        provided_secret, WEBHOOK_SECRET
    ):
        raise HTTPException(status_code=401, detail="Unauthorized")

    signal_type = str(signal.get("signal_type", "")).strip().upper()
    if signal_type != "ENTRY":
        return {"status": "ignored", "reason": "Only ENTRY signals are collected"}

    payload = clean_eth_entry_signal(signal)

    if not SUPABASE_URL or not SUPABASE_KEY:
        raise HTTPException(status_code=503, detail="Supabase environment variables are missing")

    try:
        response = await asyncio.to_thread(
            requests.post,
            f"{SUPABASE_URL.rstrip('/')}/rest/v1/{ETH_TABLE_NAME}",
            headers={**supabase_headers(), "Prefer": "return=minimal"},
            json=payload,
            timeout=12,
        )
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Supabase request failed")

    if response.status_code not in (200, 201, 204):
        # Preserve meaningful database errors for diagnosis, without exposing keys.
        print("signals_ETH insertion failed:", response.status_code, response.text[:500])
        raise HTTPException(
            status_code=502,
            detail={"supabase_status": response.status_code, "error": response.text[:500]},
        )

    print("signals_ETH INSERTED:", payload["id_trade"], response.status_code)
    return {
        "status": "inserted",
        "table": ETH_TABLE_NAME,
        "id_trade": payload["id_trade"],
        "supabase_status_code": response.status_code,
    }


@app.post("/score-test")
async def score_test(
    request: Request,
):
    signal = await request.json()

    model, encoders = load_model()

    if (
        model is None
        or encoders is None
    ):
        return {
            "status": "no_model",
            "message": (
                "Train the model first "
                "using /train."
            ),
        }

    X_signal = prepare_single_signal(
        signal,
        encoders,
    )

    probability = float(
        model.predict_proba(
            X_signal
        )[0][1]
    )

    decision = (
        "SEND"
        if probability >= ML_THRESHOLD
        else "SKIP"
    )

    return {
        "status": "scored",
        "probability": round(
            probability,
            4,
        ),
        "decision": decision,
    }


@app.get("/test-supabase")
def test_supabase():
    try:
        url = (
            f"{SUPABASE_URL}/rest/v1/"
            f"{TABLE_NAME}"
        )

        params = {
            "select": (
                "id,id_trade,symbol,result,"
                "ml_probability,ml_decision"
            ),
            "limit": "5",
            "order": "created_at.desc",
        }

        response = requests.get(
            url,
            headers=supabase_headers(),
            params=params,
        )

        return {
            "status": (
                "connected"
                if response.status_code == 200
                else "error"
            ),
            "supabase_status_code": (
                response.status_code
            ),
            "supabase_response": (
                response.json()
                if response.text
                else []
            ),
            "raw_response": response.text,
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
        }


@app.get("/debug-counts")
def debug_counts():
    try:
        url = (
            f"{SUPABASE_URL}/rest/v1/"
            f"{TABLE_NAME}"
        )

        response = requests.get(
            url,
            headers=supabase_headers(),
            params={
                "select": (
                    "id_trade,symbol,"
                    "signal_type,result,"
                    "reached_2r,"
                    "ml_probability,"
                    "ml_decision,"
                    "created_at"
                ),
                "limit": "20",
                "order": "created_at.desc",
            },
        )

        if response.status_code != 200:
            return {
                "status": "error",
                "code": (
                    response.status_code
                ),
                "response": (
                    response.text
                ),
            }

        recent_rows = response.json()

        all_response = requests.get(
            url,
            headers=supabase_headers(),
            params={
                "select": (
                    "result,"
                    "signal_type,"
                    "ml_decision"
                ),
            },
        )

        result_counts = {}

        signal_type_counts = {}

        ml_decision_counts = {}

        if all_response.status_code == 200:
            rows = all_response.json()

            for row in rows:
                result = str(
                    row.get(
                        "result",
                        "NULL",
                    )
                ).strip()

                signal_type = str(
                    row.get(
                        "signal_type",
                        "NULL",
                    )
                ).strip()

                ml_decision = str(
                    row.get(
                        "ml_decision",
                        "NULL",
                    )
                ).strip()

                if result == "":
                    result = "EMPTY"

                if signal_type == "":
                    signal_type = "EMPTY"

                if ml_decision == "":
                    ml_decision = "EMPTY"

                result_counts[result] = (
                    result_counts.get(
                        result,
                        0,
                    )
                    + 1
                )

                signal_type_counts[
                    signal_type
                ] = (
                    signal_type_counts.get(
                        signal_type,
                        0,
                    )
                    + 1
                )

                ml_decision_counts[
                    ml_decision
                ] = (
                    ml_decision_counts.get(
                        ml_decision,
                        0,
                    )
                    + 1
                )

        return {
            "status": "connected",
            "recent_rows": recent_rows,
            "result_counts": (
                result_counts
            ),
            "signal_type_counts": (
                signal_type_counts
            ),
            "ml_decision_counts": (
                ml_decision_counts
            ),
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
        }