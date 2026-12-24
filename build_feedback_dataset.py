import json
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

LOG_DIR = BASE_DIR / 'logs'
DATA_DIR = BASE_DIR / 'feedback_data'

PREDICTIONS_FILE = LOG_DIR / 'predictions.jsonl'
FEEDBACK_FILE = LOG_DIR / 'feedback.jsonl'

EXPERIMENT_FILE = DATA_DIR / 'feedback_experiment.jsonl'
SOURCE_FILE = DATA_DIR / 'feedback_requests.jsonl'

DATASET_FILE = DATA_DIR / 'feedback_dataset.csv'
AUDIT_FILE = DATA_DIR / 'feedback_audit.csv'
REPORT_FILE = DATA_DIR / 'feedback_validation_report.json'

EXPECTED_MODEL_VERSION = '1.0.0'
EXPECTED_ROWS = 563


def read_jsonl(path):

    with open(path, encoding='utf-8') as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def main():

    # 1. Load model metadata

    with open(
        BASE_DIR / 'training_report.json',
        encoding='utf-8'
    ) as file:

        report = json.load(file)

    feature_columns = report['data']['feature_columns']
    target_column = report['data']['target']

    # 2. Load experiment records

    experiment = pd.DataFrame(
        read_jsonl(EXPERIMENT_FILE)
    )

    experiment_predictions = experiment.loc[
        experiment['stage'] == 'prediction',
        [
            'source_index',
            'request_id',
            'model_version',
            'prediction',
            'churn_probability'
        ]
    ].copy()

    experiment_feedback = experiment.loc[
        experiment['stage'] == 'feedback',
        [
            'source_index',
            'request_id',
            'actual_churn',
            'status'
        ]
    ].copy()

    experiment_pairs = experiment_predictions.merge(
        experiment_feedback,
        on=['source_index', 'request_id'],
        how='inner',
        validate='one_to_one'
    )

    experiment_ids = set(
        experiment_pairs['request_id']
    )

    # 3. Load service logs

    predictions_all = pd.DataFrame(
        read_jsonl(PREDICTIONS_FILE)
    )

    feedback_all = pd.DataFrame(
        read_jsonl(FEEDBACK_FILE)
    )

    print('Total prediction log records:', len(predictions_all))
    print('Total feedback log records:', len(feedback_all))

    # 4. Select only current experiment records

    predictions = predictions_all.loc[
        predictions_all['request_id'].isin(experiment_ids)
    ].copy()

    feedback = feedback_all.loc[
        feedback_all['request_id'].isin(experiment_ids)
    ].copy()

    print('Selected predictions:', len(predictions))
    print('Selected feedback records:', len(feedback))

    print(
        'Excluded feedback records:',
        len(feedback_all) - len(feedback)
    )

    # 5. Join service logs

    merged = predictions.merge(
        feedback,
        on='request_id',
        how='inner',
        suffixes=('_prediction', '_feedback'),
        validate='one_to_one'
    )

    # 6. Restore source indices and experiment order

    merged = merged.merge(
        experiment_pairs[
            ['request_id', 'source_index']
        ],
        on='request_id',
        how='inner',
        validate='one_to_one'
    )

    merged = merged.sort_values(
        'source_index'
    ).reset_index(drop=True)

    # 7. Extract model features

    features = pd.DataFrame(
        merged['features'].tolist()
    )

    features = features[feature_columns]

    # 8. Build labeled dataset

    dataset = features.copy()

    dataset[target_column] = (
        merged['actual_churn'].astype(int)
    )

    # 9. Build audit dataset

    audit = merged[[
        'source_index',
        'request_id',
        'timestamp',
        'feedback_timestamp',
        'model_version_prediction',
        'model_version_feedback',
        'prediction',
        'churn_probability',
        'actual_churn'
    ]].copy()

    audit['prediction_correct'] = (
        audit['prediction'] == audit['actual_churn']
    )

    # 10. Load source records for validation only

    source_records = read_jsonl(SOURCE_FILE)

    expected_features = pd.DataFrame([
        record['features']
        for record in source_records
    ])[feature_columns]

    expected_targets = [
        record['actual_churn']
        for record in source_records
    ]

    # Compare feature values, including missing values

    try:

        pd.testing.assert_frame_equal(
            features.reset_index(drop=True),
            expected_features.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=1e-10
        )

        features_match = True

    except AssertionError:

        features_match = False

    # Compare service logs with experiment records

    experiment_sorted = experiment_pairs.sort_values(
        'source_index'
    ).reset_index(drop=True)

    # 11. Validate results

    checks = {

        'Experiment prediction count': (
            len(experiment_predictions) == EXPECTED_ROWS
        ),

        'Experiment feedback count': (
            len(experiment_feedback) == EXPECTED_ROWS
        ),

        'Experiment unique request IDs': (
            len(experiment_ids) == EXPECTED_ROWS
        ),

        'Experiment feedback accepted': (
            experiment_feedback['status'].isin(
                ['accepted', 'already_received']
            ).all()
        ),

        'Prediction log coverage': (
            set(predictions['request_id']) == experiment_ids
        ),

        'Feedback log coverage': (
            set(feedback['request_id']) == experiment_ids
        ),

        'Merged row count': (
            len(merged) == EXPECTED_ROWS
        ),

        'Unique request IDs': (
            merged['request_id'].is_unique
        ),

        'Unique source indices': (
            merged['source_index'].is_unique
        ),

        'Complete source coverage': (
            merged['source_index'].tolist()
            == list(range(EXPECTED_ROWS))
        ),

        'Prediction model version': (
            merged['model_version_prediction']
            .eq(EXPECTED_MODEL_VERSION).all()
        ),

        'Feedback model version': (
            merged['model_version_feedback']
            .eq(EXPECTED_MODEL_VERSION).all()
        ),

        'Experiment model version': (
            experiment_sorted['model_version']
            .eq(EXPECTED_MODEL_VERSION).all()
        ),

        'Feedback timestamp validity': (
            pd.to_datetime(
                merged['feedback_timestamp'],
                utc=True
            )
            >= pd.to_datetime(
                merged['timestamp'],
                utc=True
            )
        ).all(),

        'Correct feature names': all(
            set(record) == set(feature_columns)
            for record in merged['features']
        ),

        'Correct dataset columns': (
            dataset.columns.tolist()
            == feature_columns + [target_column]
        ),

        'Correct dataset shape': (
            dataset.shape == (
                EXPECTED_ROWS,
                len(feature_columns) + 1
            )
        ),

        'No missing target values': (
            merged['actual_churn'].notna().all()
        ),

        'Valid target values': (
            merged['actual_churn'].isin([0, 1]).all()
        ),

        'Valid predictions': (
            merged['prediction'].isin([0, 1]).all()
        ),

        'Valid probabilities': (
            merged['churn_probability']
            .between(0, 1).all()
        ),

        'Source features match': features_match,

        'Source targets match': (
            dataset[target_column].tolist()
            == expected_targets
        ),

        'Experiment targets match': (
            merged['actual_churn'].tolist()
            == experiment_sorted['actual_churn'].tolist()
        ),

        'Experiment predictions match': (
            merged['prediction'].tolist()
            == experiment_sorted['prediction'].tolist()
        ),

        'Experiment request IDs match': (
            merged['request_id'].tolist()
            == experiment_sorted['request_id'].tolist()
        ),

        'Artificial test record excluded': (
            '6bc7a4e1-bec6-4d6d-a3ad-c11cc5b5d023'
            not in set(merged['request_id'])
        )
    }

    checks = {
        name: bool(result)
        for name, result in checks.items()
    }

    print('\nValidation results')

    for name, result in checks.items():

        print(
            f'{name}: '
            f'{"PASSED" if result else "FAILED"}'
        )

    all_passed = all(checks.values())

    print('\nAll checks passed:', all_passed)

    # Do not export invalid data

    if not all_passed:

        raise ValueError(
            'Feedback dataset validation failed'
        )

    # 12. Export validated datasets

    dataset.to_csv(
        DATASET_FILE,
        index=False,
        encoding='utf-8'
    )

    audit.to_csv(
        AUDIT_FILE,
        index=False,
        encoding='utf-8'
    )

    # 13. Save validation report

    validation_report = {

        'model_version': EXPECTED_MODEL_VERSION,

        'source': 'service_prediction_and_feedback_logs',

        'feedback_type': 'simulated_historical_feedback',

        'dataset_rows': len(dataset),

        'feature_count': len(feature_columns),

        'target': target_column,

        'class_distribution': {
            str(key): int(value)
            for key, value in
            dataset[target_column].value_counts().items()
        },

        'excluded_feedback_records': (
            len(feedback_all) - len(feedback)
        ),

        'checks': checks,

        'all_checks_passed': all_passed
    }

    with open(
        REPORT_FILE,
        'w',
        encoding='utf-8'
    ) as file:

        json.dump(
            validation_report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print('\nExport results')

    print('Dataset shape:', dataset.shape)
    print('Audit shape:', audit.shape)

    print('\nTarget distribution:')
    print(dataset[target_column].value_counts())

    print('\nCreated files:')

    for path in [
        DATASET_FILE,
        AUDIT_FILE,
        REPORT_FILE
    ]:

        print(
            f'{path.name}: '
            f'{path.stat().st_size} bytes'
        )


if __name__ == '__main__':
    main()