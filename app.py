import os
import json
import time
import uuid
import joblib
import threading
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

from fastapi import (
    FastAPI,
    Request,
    Response,
    HTTPException
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt
)

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST
)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_VERSION = os.getenv(
    'MODEL_VERSION',
    '1.0.0'
)

MODEL_PATH = Path(
    os.getenv(
        'MODEL_PATH',
        str(BASE_DIR / 'churn_random_forest.joblib')
    )
)

TRAINING_REPORT_PATH = Path(
    os.getenv(
        'TRAINING_REPORT_PATH',
        str(BASE_DIR / 'training_report.json')
    )
)


# Validate model artifacts

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f'Model file not found: {MODEL_PATH}'
    )

if not TRAINING_REPORT_PATH.is_file():
    raise FileNotFoundError(
        f'Training report not found: {TRAINING_REPORT_PATH}'
    )


# Load model

model = joblib.load(MODEL_PATH)


# Load feature configuration

with open(
    TRAINING_REPORT_PATH,
    encoding='utf-8'
) as file:

    report = json.load(file)

feature_columns = report['data']['feature_columns']


# Validate model input features

model_feature_columns = list(
    model.named_steps['preprocess'].feature_names_in_
)

if model_feature_columns != feature_columns:

    raise ValueError(
        'Model features do not match training report'
    )

if set(model.classes_) != {0, 1}:

    raise ValueError(
        'Unexpected model target classes'
    )


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(

    title='Customer Churn Prediction API',

    description='Сервис прогнозирования оттока клиентов',

    version=MODEL_VERSION
)


# ============================================================
# INPUT SCHEMA
# ============================================================

class CustomerData(BaseModel):

    model_config = ConfigDict(
        extra='forbid',
        str_strip_whitespace=True,
        allow_inf_nan=False
    )

    Tenure: float | None
    PreferredLoginDevice: str
    CityTier: int
    WarehouseToHome: float | None
    PreferredPaymentMode: str
    Gender: str
    HourSpendOnApp: float | None
    NumberOfDeviceRegistered: int
    PreferedOrderCat: str
    SatisfactionScore: int
    MaritalStatus: str
    NumberOfAddress: int
    Complain: int
    OrderAmountHikeFromlastYear: float | None
    CouponUsed: float | None
    OrderCount: float | None
    DaySinceLastOrder: float | None
    CashbackAmount: float


# ============================================================
# LOGGING
# ============================================================

LOG_DIR = Path(
    os.getenv(
        'LOG_DIR',
        str(BASE_DIR / 'logs')
    )
)

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PREDICTIONS_FILE = LOG_DIR / 'predictions.jsonl'

FEEDBACK_FILE = LOG_DIR / 'feedback.jsonl'

log_lock = threading.Lock()


def log_prediction(data, prediction, probability):

    request_id = str(uuid.uuid4())

    record = {

        'request_id': request_id,

        'timestamp': datetime.now(
            timezone.utc
        ).isoformat(),

        'model_version': MODEL_VERSION,

        'features': data,

        'prediction': prediction,

        'churn_probability': probability
    }

    with log_lock:

        with open(
            PREDICTIONS_FILE,
            'a',
            encoding='utf-8'
        ) as file:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + '\n'
            )

    return request_id


# ============================================================
# PROMETHEUS METRICS
# ============================================================

REQUEST_COUNT = Counter(

    'churn_predict_requests_total',

    'Number of prediction requests',

    ['status']
)

for status in ['2xx', '3xx', '4xx', '5xx']:

    REQUEST_COUNT.labels(status=status)


REQUEST_LATENCY = Histogram(

    'churn_predict_duration_seconds',

    'Prediction request duration in seconds',

    buckets=(
        0.005, 0.01, 0.025, 0.05, 0.1,
        0.2, 0.3, 0.5, 1, 2.5, 5
    )
)


# Active model version metric

MODEL_INFO = Gauge(

    'churn_model_info',

    'Currently loaded model version',

    ['model_version']
)

MODEL_INFO.labels(
    model_version=MODEL_VERSION
).set(1)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get('/health')
def health():

    return {

        'status': 'healthy',

        'model_version': MODEL_VERSION
    }


# ============================================================
# PREDICTION
# ============================================================

@app.post('/predict')
def predict(customer: CustomerData):

    data = customer.model_dump()

    # Normalize categorical values

    if data['PreferredLoginDevice'] == 'Phone':

        data['PreferredLoginDevice'] = 'Mobile Phone'

    if data['PreferredPaymentMode'] == 'CC':

        data['PreferredPaymentMode'] = 'Credit Card'


    # Prepare model input

    X = pd.DataFrame(
        [data],
        columns=feature_columns
    )


    # Generate prediction

    prediction = int(
        model.predict(X)[0]
    )

    positive_index = list(
        model.classes_
    ).index(1)

    probability = float(
        model.predict_proba(X)[0, positive_index]
    )


    # Store prediction

    request_id = log_prediction(

        data,

        prediction,

        probability
    )


    return {

        'request_id': request_id,

        'prediction': prediction,

        'churn_probability': probability,

        'model_version': MODEL_VERSION
    }


# ============================================================
# REQUEST MONITORING
# ============================================================

@app.middleware('http')
async def monitor_requests(
    request: Request,
    call_next
):

    if request.url.path != '/predict':

        return await call_next(request)

    start_time = time.perf_counter()

    status_code = 500

    try:

        response = await call_next(request)

        status_code = response.status_code

        return response

    finally:

        duration = (
            time.perf_counter() - start_time
        )

        REQUEST_COUNT.labels(

            status=f'{status_code // 100}xx'

        ).inc()

        REQUEST_LATENCY.observe(duration)


@app.get('/metrics', include_in_schema=False)
def prometheus_metrics():

    return Response(

        content=generate_latest(),

        media_type=CONTENT_TYPE_LATEST
    )


# ============================================================
# FEEDBACK
# ============================================================

class FeedbackData(BaseModel):

    model_config = ConfigDict(

        extra='forbid',

        str_strip_whitespace=True
    )

    request_id: uuid.UUID

    actual_churn: StrictInt = Field(

        ge=0,

        le=1
    )


def find_record(file_path, request_id):

    if not file_path.exists():

        return None

    with open(
        file_path,
        'r',
        encoding='utf-8'
    ) as file:

        for line in file:

            if not line.strip():

                continue

            record = json.loads(line)

            if record.get('request_id') == request_id:

                return record

    return None


@app.post('/feedback')
def receive_feedback(feedback: FeedbackData):

    request_id = str(feedback.request_id)

    with log_lock:

        prediction_record = find_record(

            PREDICTIONS_FILE,

            request_id
        )

        if prediction_record is None:

            raise HTTPException(

                status_code=404,

                detail='Prediction not found'
            )


        existing_feedback = find_record(

            FEEDBACK_FILE,

            request_id
        )

        if existing_feedback is not None:

            if (
                existing_feedback['actual_churn']
                == feedback.actual_churn
            ):

                return {

                    'status': 'already_received',

                    'request_id': request_id,

                    'actual_churn': feedback.actual_churn
                }

            raise HTTPException(

                status_code=409,

                detail='Conflicting feedback already exists'
            )


        # Preserve the version of the original prediction

        record = {

            'request_id': request_id,

            'feedback_timestamp': datetime.now(
                timezone.utc
            ).isoformat(),

            'model_version': prediction_record[
                'model_version'
            ],

            'actual_churn': feedback.actual_churn
        }


        with open(
            FEEDBACK_FILE,
            'a',
            encoding='utf-8'
        ) as file:

            file.write(

                json.dumps(
                    record,
                    ensure_ascii=False
                ) + '\n'
            )


    return {

        'status': 'accepted',

        'request_id': request_id,

        'actual_churn': feedback.actual_churn,

        'model_version': record['model_version']
    }