import json
import hashlib
from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

FEEDBACK_DIR = BASE_DIR / 'feedback_data'

DRIFT_DIR = BASE_DIR / 'drift_data'

TRAINING_REPORT_PATH = BASE_DIR / 'training_report.json'

ORIGINAL_TRAIN_PATH = FEEDBACK_DIR / 'original_train.csv'

FEEDBACK_DATASET_PATH = FEEDBACK_DIR / 'feedback_dataset.csv'

BASELINE_REFERENCE_PATH = DRIFT_DIR / 'reference.csv'

NEW_REFERENCE_PATH = DRIFT_DIR / 'reference_v1.1.0.csv'


def calculate_md5(path):

    return hashlib.md5(
        path.read_bytes()
    ).hexdigest()


# ============================================================
# LOAD SOURCE DATA
# ============================================================

required_files = [
    TRAINING_REPORT_PATH,
    ORIGINAL_TRAIN_PATH,
    FEEDBACK_DATASET_PATH,
    BASELINE_REFERENCE_PATH
]

for path in required_files:

    assert path.is_file(), f'File not found: {path}'

baseline_reference_md5 = calculate_md5(
    BASELINE_REFERENCE_PATH
)

with open(
    TRAINING_REPORT_PATH,
    encoding='utf-8'
) as file:

    report = json.load(file)

feature_columns = report['data']['feature_columns']

target_column = report['data']['target']

original_train = pd.read_csv(ORIGINAL_TRAIN_PATH)

feedback_dataset = pd.read_csv(FEEDBACK_DATASET_PATH)

print('Original training shape:', original_train.shape)

print('Feedback dataset shape:', feedback_dataset.shape)


# ============================================================
# VALIDATE SOURCE DATA
# ============================================================

expected_columns = set(
    feature_columns + [target_column]
)

assert len(original_train) == 4504

assert len(feedback_dataset) == 563

assert len(feature_columns) == 18

assert set(original_train.columns) == expected_columns

assert set(feedback_dataset.columns) == expected_columns

print('Source data validation: PASSED')


# ============================================================
# BUILD REFERENCE DATASET
# ============================================================

expanded_train = pd.concat(
    [
        original_train,
        feedback_dataset
    ],
    ignore_index=True
)

reference = expanded_train[
    feature_columns
].copy()


# ============================================================
# VALIDATE REFERENCE DATASET
# ============================================================

checks = {

    'Original training rows':
        len(original_train) == 4504,

    'Feedback rows':
        len(feedback_dataset) == 563,

    'Reference rows':
        len(reference) == 5067,

    'Feature count':
        reference.shape[1] == 18,

    'Feature order':
        list(reference.columns) == feature_columns,

    'Target excluded':
        target_column not in reference.columns,

    'Expanded class distribution':
        expanded_train[target_column]
        .value_counts().to_dict() == {
            0: 4214,
            1: 853
        }
}

print('\nREFERENCE VALIDATION')

for name, passed in checks.items():

    status = 'PASSED' if passed else 'FAILED'

    print(f'{name}: {status}')

assert all(checks.values())


# ============================================================
# SAVE REFERENCE DATASET
# ============================================================

if NEW_REFERENCE_PATH.exists():

    raise FileExistsError(
        f'Reference already exists: {NEW_REFERENCE_PATH}'
    )

reference.to_csv(
    NEW_REFERENCE_PATH,
    index=False
)


# ============================================================
# VERIFY SAVED FILE
# ============================================================

saved_reference = pd.read_csv(
    NEW_REFERENCE_PATH
)

pd.testing.assert_frame_equal(
    reference,
    saved_reference,
    check_dtype=False,
    check_exact=False,
    rtol=1e-10,
    atol=1e-10
)

print('\nSaved reference validation: PASSED')

assert (
    calculate_md5(BASELINE_REFERENCE_PATH)
    == baseline_reference_md5
)

print('Baseline reference unchanged: PASSED')


# ============================================================
# FINAL RESULTS
# ============================================================

print('\nREFERENCE DATASET')

print('Model version: 1.1.0')

print('Path:', NEW_REFERENCE_PATH)

print('Shape:', saved_reference.shape)

print('Rows:', len(saved_reference))

print('Features:', len(saved_reference.columns))

print(
    'Missing values:',
    saved_reference.isna().sum().sum()
)

print(
    'Size, bytes:',
    NEW_REFERENCE_PATH.stat().st_size
)

print(
    'MD5:',
    calculate_md5(NEW_REFERENCE_PATH)
)

print('\nReference preparation: COMPLETED')
