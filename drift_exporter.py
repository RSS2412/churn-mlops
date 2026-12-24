import os
import time
import logging

from prometheus_client import (
    Gauge,
    start_http_server
)

from drift_monitor import (
    reference,
    load_predictions,
    detect_drift,
    DRIFT_FEATURES_THRESHOLD,
    MODEL_VERSION,
    REFERENCE_PATH,
    LOG_PATH
)


# ============================================================
# EXPORTER CONFIGURATION
# ============================================================

EXPORTER_PORT = int(
    os.getenv('EXPORTER_PORT', '8001')
)

CHECK_INTERVAL = int(
    os.getenv('CHECK_INTERVAL', '60')
)


# ============================================================
# LOGGING CONFIGURATION
# ============================================================

logging.basicConfig(

    level=logging.INFO,

    format='%(asctime)s | %(levelname)s | %(message)s'
)

logger = logging.getLogger('drift-exporter')


# ============================================================
# PROMETHEUS METRICS
# ============================================================

DATASET_DRIFT = Gauge(

    'data_drift_detected',

    'Dataset drift detected'
)

DRIFT_FEATURES_COUNT = Gauge(

    'data_drift_features_count',

    'Number of drifted features'
)

DRIFT_FEATURES_RATIO = Gauge(

    'data_drift_features_ratio',

    'Ratio of drifted features'
)

FEATURE_DRIFT_SCORE = Gauge(

    'data_drift_score',

    'Feature drift score',

    ['feature', 'method']
)

FEATURE_DRIFT_DETECTED = Gauge(

    'data_drift_feature_detected',

    'Feature drift detected',

    ['feature']
)

FEATURE_MISSING_DELTA = Gauge(

    'data_drift_missing_delta',

    'Change in missing values ratio',

    ['feature']
)

SAMPLE_SIZE = Gauge(

    'data_drift_sample_size',

    'Current monitoring sample size'
)

LAST_CHECK_TIMESTAMP = Gauge(

    'data_drift_last_check_timestamp',

    'Timestamp of last successful drift check'
)

CHECK_SUCCESS = Gauge(

    'data_drift_check_success',

    'Last drift check success status'
)


# ============================================================
# MODEL VERSION AND REFERENCE METRICS
# ============================================================

DRIFT_MODEL_INFO = Gauge(

    'data_drift_model_info',

    'Currently monitored model version',

    ['model_version']
)

DRIFT_MODEL_INFO.labels(

    model_version=MODEL_VERSION

).set(1)


REFERENCE_SIZE = Gauge(

    'data_drift_reference_size',

    'Reference dataset size'
)

REFERENCE_SIZE.set(len(reference))


# ============================================================
# INITIAL METRIC VALUES
# ============================================================

# Drift status is unknown before the first successful check

DATASET_DRIFT.set(float('nan'))

DRIFT_FEATURES_COUNT.set(float('nan'))

DRIFT_FEATURES_RATIO.set(float('nan'))

CHECK_SUCCESS.set(0)


# ============================================================
# UPDATE DRIFT METRICS
# ============================================================

def update_metrics():

    current = load_predictions()

    SAMPLE_SIZE.set(len(current))

    results = detect_drift(
        reference,
        current
    )

    drift_count = int(
        results['drift_detected'].sum()
    )

    drift_ratio = (
        drift_count / len(results)
    )

    dataset_drift = (
        drift_count >= DRIFT_FEATURES_THRESHOLD
    )


    # Update individual feature metrics

    for row in results.itertuples(index=False):

        FEATURE_DRIFT_SCORE.labels(

            feature=row.feature,

            method=row.method

        ).set(row.drift_score)


        FEATURE_DRIFT_DETECTED.labels(

            feature=row.feature

        ).set(int(row.drift_detected))


        FEATURE_MISSING_DELTA.labels(

            feature=row.feature

        ).set(row.missing_delta)


    # Update dataset-level metrics

    DATASET_DRIFT.set(int(dataset_drift))

    DRIFT_FEATURES_COUNT.set(drift_count)

    DRIFT_FEATURES_RATIO.set(drift_ratio)

    LAST_CHECK_TIMESTAMP.set(time.time())

    CHECK_SUCCESS.set(1)


    # Log monitoring results

    logger.info(

        'Model version: %s | '
        'Sample size: %d | '
        'Drifted features: %d/%d | '
        'Dataset drift: %s',

        MODEL_VERSION,

        len(current),

        drift_count,

        len(results),

        dataset_drift
    )


# ============================================================
# START DRIFT EXPORTER
# ============================================================

def main():

    start_http_server(

        EXPORTER_PORT,

        addr='0.0.0.0'
    )

    logger.info(

        'Drift exporter started on port %d',

        EXPORTER_PORT
    )

    logger.info(

        'Check interval: %d seconds',

        CHECK_INTERVAL
    )

    logger.info(

        'Monitored model version: %s',

        MODEL_VERSION
    )

    logger.info(

        'Reference dataset: %s',

        REFERENCE_PATH
    )

    logger.info(

        'Reference size: %d',

        len(reference)
    )

    logger.info(

        'Prediction log: %s',

        LOG_PATH
    )


    # Periodic monitoring

    while True:

        try:

            update_metrics()

        except Exception:

            CHECK_SUCCESS.set(0)

            logger.exception(
                'Drift monitoring failed'
            )

        time.sleep(CHECK_INTERVAL)


if __name__ == '__main__':

    main()
