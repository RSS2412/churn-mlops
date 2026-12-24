import os
import sys
import json
import urllib.request
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp


# ============================================================
# MONITORING CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_VERSION = os.getenv(
    'MODEL_VERSION',
    '1.0.0'
)

DATA_DIR = Path(
    os.getenv(
        'DATA_DIR',
        str(BASE_DIR / 'drift_data')
    )
)

LOG_DIR = Path(
    os.getenv(
        'LOG_DIR',
        str(BASE_DIR / 'logs')
    )
)

LOG_PATH = LOG_DIR / 'predictions.jsonl'

REFERENCE_PATH = Path(
    os.getenv(
        'REFERENCE_PATH',
        str(DATA_DIR / 'reference.csv')
    )
)

TRAINING_REPORT_PATH = Path(
    os.getenv(
        'TRAINING_REPORT_PATH',
        str(BASE_DIR / 'training_report.json')
    )
)

API_URL = os.getenv(
    'API_URL',
    'http://churn-api:8000/predict'
)


# ============================================================
# DRIFT DETECTION THRESHOLDS
# ============================================================

MIN_SAMPLES = 200

KS_THRESHOLD = 0.20

TV_THRESHOLD = 0.20

MISSING_THRESHOLD = 0.10

DRIFT_FEATURES_THRESHOLD = 3


# ============================================================
# REFERENCE DATA
# ============================================================

reference = pd.read_csv(REFERENCE_PATH)

with open(
    TRAINING_REPORT_PATH,
    encoding='utf-8'
) as file:

    report = json.load(file)

categorical_features = report['data']['categorical_features']

feature_columns = report['data']['feature_columns']


# Validate reference data

missing_columns = (
    set(feature_columns) - set(reference.columns)
)

if missing_columns:

    raise ValueError(
        f'Missing reference features: {missing_columns}'
    )

reference = reference[feature_columns].copy()

if len(reference) < MIN_SAMPLES:

    raise ValueError(
        'Insufficient reference data'
    )


# ============================================================
# SEND TEST REQUESTS
# ============================================================

def send_requests(batch_path):

    request_ids = set()

    with open(batch_path, encoding='utf-8') as file:

        for i, line in enumerate(file, start=1):

            if not line.strip():

                continue

            data = json.loads(line)

            request = urllib.request.Request(

                API_URL,

                data=json.dumps(data).encode('utf-8'),

                headers={
                    'Content-Type': 'application/json'
                },

                method='POST'
            )

            with urllib.request.urlopen(
                request,
                timeout=30
            ) as response:

                result = json.loads(response.read())

                if result.get('model_version') != MODEL_VERSION:

                    raise ValueError(
                        'API model version does not match '
                        'monitoring model version'
                    )

                request_ids.add(result['request_id'])

            if i % 50 == 0:

                print(
                    f'Sent requests: {i}',
                    flush=True
                )

    return request_ids


# ============================================================
# LOAD PREDICTIONS
# ============================================================

def load_predictions(request_ids=None):

    records = []

    if not LOG_PATH.exists():

        return pd.DataFrame(
            columns=feature_columns
        )

    with open(LOG_PATH, encoding='utf-8') as file:

        for line in file:

            if not line.strip():

                continue

            record = json.loads(line)

            # Filter predictions by model version

            if record['model_version'] != MODEL_VERSION:

                continue

            if request_ids is not None:

                if record['request_id'] not in request_ids:

                    continue

            records.append(record)

    # Select the latest monitoring window

    if request_ids is None:

        records = records[-MIN_SAMPLES:]

    return pd.DataFrame(

        [record['features'] for record in records],

        columns=feature_columns
    )


# ============================================================
# TOTAL VARIATION DISTANCE
# ============================================================

def total_variation(ref, current):

    p = ref.astype('string').fillna('__MISSING__')

    q = current.astype('string').fillna('__MISSING__')

    p = p.value_counts(normalize=True)

    q = q.value_counts(normalize=True)

    categories = p.index.union(q.index)

    p = p.reindex(
        categories,
        fill_value=0
    )

    q = q.reindex(
        categories,
        fill_value=0
    )

    return float(
        0.5 * (p - q).abs().sum()
    )


# ============================================================
# DRIFT DETECTION
# ============================================================

def detect_drift(reference, current):

    if len(current) < MIN_SAMPLES:

        raise ValueError(
            'Insufficient monitoring data'
        )

    results = []

    for column in feature_columns:

        ref = reference[column]

        cur = current[column]

        missing_delta = abs(

            ref.isna().mean()
            - cur.isna().mean()
        )

        # Categorical features

        if column in categorical_features:

            method = 'TV'

            score = total_variation(
                ref,
                cur
            )

            threshold = TV_THRESHOLD

        # Numerical features

        else:

            method = 'KS'

            threshold = KS_THRESHOLD

            ref_valid = ref.dropna()

            cur_valid = cur.dropna()

            if (
                len(ref_valid) > 0
                and len(cur_valid) > 0
            ):

                score = float(

                    ks_2samp(
                        ref_valid,
                        cur_valid
                    ).statistic
                )

            else:

                score = float('nan')

        drift_detected = bool(

            score >= threshold

            or missing_delta >= MISSING_THRESHOLD
        )

        results.append({

            'feature': column,

            'method': method,

            'drift_score': score,

            'threshold': threshold,

            'missing_delta': missing_delta,

            'drift_detected': drift_detected
        })

    return pd.DataFrame(results)


# ============================================================
# MAIN MONITORING SCENARIO
# ============================================================

def main():

    mode = (
        sys.argv[1]
        if len(sys.argv) > 1
        else 'latest'
    )

    if mode in ['normal', 'drift']:

        batch_path = (
            DATA_DIR / f'{mode}_requests.jsonl'
        )

        request_ids = send_requests(batch_path)

        current = load_predictions(request_ids)

        if len(current) != len(request_ids):

            raise ValueError(
                'Prediction log is incomplete'
            )

    elif mode == 'latest':

        current = load_predictions()

    else:

        raise ValueError(
            'Use normal, drift or latest'
        )


    # Generate drift report

    results = detect_drift(
        reference,
        current
    )

    results = results.sort_values(

        'drift_score',

        ascending=False
    )

    drift_count = int(
        results['drift_detected'].sum()
    )

    dataset_drift = (
        drift_count >= DRIFT_FEATURES_THRESHOLD
    )


    # Display monitoring results

    print('\nDATA DRIFT REPORT')

    print('Model version:', MODEL_VERSION)

    print('Reference path:', REFERENCE_PATH)

    print('Prediction log:', LOG_PATH)

    print('Reference size:', len(reference))

    print('Current size:', len(current))

    print(
        results.round(4).to_string(index=False)
    )

    print('\nDrifted features:', drift_count)

    print('Dataset drift detected:', dataset_drift)


    # Save report

    output_path = DATA_DIR / f'{mode}_report.csv'

    results.to_csv(
        output_path,
        index=False
    )

    print('Report saved:', output_path)


if __name__ == '__main__':

    main()
