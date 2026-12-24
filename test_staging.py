
import json
import time
import urllib.request
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from prometheus_client.parser import text_string_to_metric_families


# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "deployment_v1.1.0"
LOG_DIR = BASE_DIR / "logs_staging_v1.1.0"
REPORT_DIR = BASE_DIR / "staging_test_results"

BASELINE_URL = "http://churn-api:8000"
STAGING_URL = "http://churn-api-staging:8000"

BASELINE_VERSION = "1.0.0"
CANDIDATE_VERSION = "1.1.0"

PROBABILITY_TOLERANCE = 1e-10

REPORT_DIR.mkdir(parents=True, exist_ok=True)

checks = {}


def check(name, condition):
    checks[name] = bool(condition)
    status = "PASSED" if condition else "FAILED"
    print(f"{name}: {status}")


def request_json(url, payload=None):
    if payload is None:
        request = urllib.request.Request(url)
    else:
        request = urllib.request.Request(
            url,
            data=json.dumps(
                payload,
                allow_nan=False
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

    with urllib.request.urlopen(
        request, timeout=30
    ) as response:
        return json.loads(response.read().decode())


def read_jsonl(path):
    if not path.exists():
        return []

    with path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def read_metrics(url):
    with urllib.request.urlopen(
        url + "/metrics", timeout=30
    ) as response:
        content = response.read().decode()

    return [
        sample
        for family in text_string_to_metric_families(content)
        for sample in family.samples
    ]


def metric_value(samples, name, labels=None):
    labels = labels or {}

    values = [
        sample.value
        for sample in samples
        if sample.name == name
        and all(
            sample.labels.get(key) == value
            for key, value in labels.items()
        )
    ]

    return sum(values)


# ==================================================
# 2. API health and model versions
# ==================================================

print("\nAPI HEALTH")

baseline_health = request_json(
    BASELINE_URL + "/health"
)

candidate_health = request_json(
    STAGING_URL + "/health"
)

print("Baseline:", baseline_health)
print("Candidate:", candidate_health)

check(
    "Baseline API health",
    baseline_health["status"] == "healthy"
)

check(
    "Candidate API health",
    candidate_health["status"] == "healthy"
)

check(
    "Baseline model version",
    baseline_health["model_version"] == BASELINE_VERSION
)

check(
    "Candidate model version",
    candidate_health["model_version"] == CANDIDATE_VERSION
)

assert all(checks.values()), "API health validation failed"


# ==================================================
# 3. Holdout dataset validation
# ==================================================

print("\nHOLDOUT DATA VALIDATION")

holdout = pd.read_csv(
    DATA_DIR / "holdout.csv"
)

expected = pd.read_csv(
    DATA_DIR / "holdout_predictions.csv"
)

with open(
    DATA_DIR / "candidate_training_report.json",
    encoding="utf-8"
) as file:
    training_report = json.load(file)

feature_columns = training_report["data"]["feature_columns"]
target_column = training_report["data"]["target"]

expected = expected.sort_values(
    "holdout_row"
).reset_index(drop=True)

check(
    "Holdout dataset shape",
    holdout.shape == (563, 19)
)

check(
    "Expected predictions shape",
    expected.shape == (563, 8)
)

check(
    "Feature order",
    holdout.columns.tolist()
    == feature_columns + [target_column]
)

check(
    "Holdout row alignment",
    expected["holdout_row"].tolist()
    == list(range(len(holdout)))
)

check(
    "Actual labels alignment",
    np.array_equal(
        holdout[target_column].to_numpy(),
        expected["actual_churn"].to_numpy()
    )
)

assert all(checks.values()), "Holdout validation failed"


# ==================================================
# 4. API prediction testing
# ==================================================

print("\nAPI PREDICTION TEST")

metrics_before = read_metrics(STAGING_URL)

requests_before = metric_value(
    metrics_before,
    "churn_predict_requests_total",
    {"status": "2xx"}
)

duration_count_before = metric_value(
    metrics_before,
    "churn_predict_duration_seconds_count"
)

results = []
started = time.perf_counter()

for index, row in holdout.iterrows():

    features = json.loads(
        row[feature_columns].to_json()
    )

    prediction = request_json(
        STAGING_URL + "/predict",
        features
    )

    results.append({
        "holdout_row": index,
        "request_id": prediction["request_id"],
        "model_version": prediction["model_version"],
        "actual_churn": int(row[target_column]),
        "api_prediction": prediction["prediction"],
        "api_probability": prediction["churn_probability"],
        "expected_prediction": int(
            expected.loc[index, "candidate_prediction"]
        ),
        "expected_probability": float(
            expected.loc[index, "candidate_probability"]
        )
    })

    if (index + 1) % 100 == 0:
        print(
            f"Processed: {index + 1}/{len(holdout)}"
        )

elapsed = time.perf_counter() - started

results_df = pd.DataFrame(results)

results_df["prediction_matches"] = (
    results_df["api_prediction"]
    == results_df["expected_prediction"]
)

results_df["probability_difference"] = (
    results_df["api_probability"]
    - results_df["expected_probability"]
).abs()

results_df["probability_matches"] = (
    results_df["probability_difference"]
    <= PROBABILITY_TOLERANCE
)

print(f"Processed: {len(results_df)}/{len(holdout)}")
print(f"Elapsed time: {elapsed:.3f} sec")

check(
    "All predictions received",
    len(results_df) == 563
)

check(
    "Unique request IDs",
    results_df["request_id"].is_unique
)

check(
    "Prediction model versions",
    results_df["model_version"].eq(
        CANDIDATE_VERSION
    ).all()
)

check(
    "Prediction classes match",
    results_df["prediction_matches"].all()
)

check(
    "Prediction probabilities match",
    results_df["probability_matches"].all()
)

print(
    "Matching predictions:",
    int(results_df["prediction_matches"].sum())
)

print(
    "Matching probabilities:",
    int(results_df["probability_matches"].sum())
)

print(
    "Maximum probability difference:",
    results_df["probability_difference"].max()
)


# ==================================================
# 5. Feedback testing
# ==================================================

print("\nFEEDBACK TEST")

feedback_results = []

# Test one observation from each target class
feedback_sample = results_df.groupby(
    "actual_churn"
).head(1)

for _, row in feedback_sample.iterrows():

    payload = {
        "request_id": row["request_id"],
        "actual_churn": int(row["actual_churn"])
    }

    response = request_json(
        STAGING_URL + "/feedback",
        payload
    )

    feedback_results.append({
        **payload,
        "response": response
    })

    print(response)

check(
    "Feedback accepted",
    len(feedback_results) == 2
    and all(
        item["response"].get("status") == "accepted"
        for item in feedback_results
    )
)

check(
    "Feedback model versions",
    all(
        item["response"].get("model_version")
        == CANDIDATE_VERSION
        for item in feedback_results
    )
)


# ==================================================
# 6. Prediction and feedback logs
# ==================================================

print("\nLOG VALIDATION")

prediction_logs = read_jsonl(
    LOG_DIR / "predictions.jsonl"
)

feedback_logs = read_jsonl(
    LOG_DIR / "feedback.jsonl"
)

request_ids = set(results_df["request_id"])

selected_predictions = [
    record for record in prediction_logs
    if record["request_id"] in request_ids
]

feedback_ids = {
    item["request_id"]
    for item in feedback_results
}

selected_feedback = [
    record for record in feedback_logs
    if record["request_id"] in feedback_ids
]

check(
    "Prediction log coverage",
    len(selected_predictions) == 563
    and {
        record["request_id"]
        for record in selected_predictions
    } == request_ids
)

check(
    "Prediction log versions",
    all(
        record["model_version"] == CANDIDATE_VERSION
        for record in selected_predictions
    )
)

check(
    "Prediction log feature structure",
    all(
        set(record["features"]) == set(feature_columns)
        for record in selected_predictions
    )
)

api_by_id = results_df.set_index(
    "request_id"
).to_dict("index")

check(
    "Prediction log values",
    all(
        record["prediction"]
        == api_by_id[record["request_id"]]["api_prediction"]
        and abs(
            record["churn_probability"]
            - api_by_id[record["request_id"]]["api_probability"]
        ) <= PROBABILITY_TOLERANCE
        for record in selected_predictions
    )
)

check(
    "Feedback log coverage",
    len(selected_feedback) == 2
    and {
        record["request_id"]
        for record in selected_feedback
    } == feedback_ids
)

check(
    "Feedback log versions",
    all(
        record["model_version"] == CANDIDATE_VERSION
        for record in selected_feedback
    )
)

actual_by_id = {
    item["request_id"]: item["actual_churn"]
    for item in feedback_results
}

check(
    "Feedback actual labels",
    all(
        record["actual_churn"]
        == actual_by_id[record["request_id"]]
        for record in selected_feedback
    )
)


# ==================================================
# 7. API Prometheus metrics
# ==================================================

print("\nPROMETHEUS METRICS")

metrics_after = read_metrics(STAGING_URL)

requests_after = metric_value(
    metrics_after,
    "churn_predict_requests_total",
    {"status": "2xx"}
)

duration_count_after = metric_value(
    metrics_after,
    "churn_predict_duration_seconds_count"
)

request_delta = requests_after - requests_before

duration_delta = (
    duration_count_after - duration_count_before
)

model_info = metric_value(
    metrics_after,
    "churn_model_info",
    {"model_version": CANDIDATE_VERSION}
)

check(
    "Prometheus model version metric",
    model_info == 1
)

check(
    "Prometheus successful request counter",
    request_delta == 563
)

check(
    "Prometheus latency histogram count",
    duration_delta == 563
)

print("Successful request counter delta:", request_delta)
print("Latency histogram count delta:", duration_delta)
print("Model info:", model_info)


# ==================================================
# 8. Save test results
# ==================================================

passed_count = sum(checks.values())
total_count = len(checks)
all_passed = all(checks.values())

report = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "test_mode": "experimental_staging",
    "baseline_model_version": BASELINE_VERSION,
    "candidate_model_version": CANDIDATE_VERSION,
    "holdout_size": len(holdout),
    "predictions_received": len(results_df),
    "matching_predictions": int(
        results_df["prediction_matches"].sum()
    ),
    "matching_probabilities": int(
        results_df["probability_matches"].sum()
    ),
    "probability_tolerance": PROBABILITY_TOLERANCE,
    "maximum_probability_difference": float(
        results_df["probability_difference"].max()
    ),
    "prediction_test_duration_seconds": elapsed,
    "feedback_records_tested": len(feedback_results),
    "prometheus_request_delta": request_delta,
    "prometheus_histogram_count_delta": duration_delta,
    "checks": checks,
    "passed_checks": passed_count,
    "total_checks": total_count,
    "all_checks_passed": all_passed,
    "production_model_changed": False,
    "holdout_feedback_for_retraining": False,
    "prometheus_server_integration_tested": False,
    "grafana_integration_tested": False
}

results_df.to_csv(
    REPORT_DIR / "staging_predictions.csv",
    index=False
)

pd.DataFrame([
    {
        "check": name,
        "passed": passed
    }
    for name, passed in checks.items()
]).to_csv(
    REPORT_DIR / "staging_checks.csv",
    index=False
)

with open(
    REPORT_DIR / "staging_test_report.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        report,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nFINAL TEST SUMMARY")
print(f"Checks passed: {passed_count}/{total_count}")
print("All checks passed:", all_passed)
print("Reports directory:", REPORT_DIR)

assert all_passed, "Staging validation failed"

print("\nSTAGING API TEST: COMPLETED")
