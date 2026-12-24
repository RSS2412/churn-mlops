
import json

from pathlib import Path

import mlflow
import mlflow.sklearn

import numpy as np
import pandas as pd
import joblib

from mlflow import MlflowClient


REPO_PATH = Path('/content/churn_mlops')

COMPARISON_PATH = REPO_PATH / 'model_comparison'

TRACKING_URI = (
    'sqlite:////content/mlflow_tracking/mlflow.db'
)

REGISTERED_MODEL_NAME = 'ChurnRandomForest'

mlflow.set_tracking_uri(TRACKING_URI)

mlflow.set_registry_uri(TRACKING_URI)

client = MlflowClient()


# Load registration report

with open(
    COMPARISON_PATH / 'mlflow_registration_report.json',
    encoding='utf-8'
) as file:

    registration_report = json.load(file)


# Create registered model

existing_models = {

    model.name

    for model in client.search_registered_models()
}

if REGISTERED_MODEL_NAME not in existing_models:

    client.create_registered_model(

        name=REGISTERED_MODEL_NAME,

        description=(
            'Random Forest model for customer churn '
            'prediction with feedback-based updates.'
        )
    )

existing_versions = client.search_model_versions(

    f"name = '{REGISTERED_MODEL_NAME}'"
)

assert not existing_versions, (
    'Registered versions already exist. '
    'Do not create duplicate versions.'
)

registry_versions = []


# Register each model version

for run in registration_report['runs']:

    registered_version = mlflow.register_model(

        model_uri=run['model_uri'],

        name=REGISTERED_MODEL_NAME,

        await_registration_for=300
    )

    version_number = str(
        registered_version.version
    )

    client.set_model_version_tag(

        REGISTERED_MODEL_NAME,

        version_number,

        'project_model_version',

        run['model_version']
    )

    client.set_model_version_tag(

        REGISTERED_MODEL_NAME,

        version_number,

        'model_status',

        run['model_status']
    )

    client.set_model_version_tag(

        REGISTERED_MODEL_NAME,

        version_number,

        'holdout_f1',

        str(run['holdout_f1'])
    )

    client.set_model_version_tag(

        REGISTERED_MODEL_NAME,

        version_number,

        'original_model_md5',

        run['model_md5']
    )

    registry_versions.append({

        'registry_version': version_number,

        'project_model_version':
            run['model_version'],

        'alias': run['model_role'],

        'status': run['model_status'],

        'run_id': run['run_id'],

        'holdout_f1': run['holdout_f1']
    })

    print(
        'Registered:',
        run['model_version'],
        '| Registry version:',
        version_number
    )


# Load validation dataset

with open(
    REPO_PATH / 'reports' / 'training_report.json',
    encoding='utf-8'
) as file:

    training_report = json.load(file)

feature_columns = (
    training_report['data']['feature_columns']
)

holdout = pd.read_csv(
    REPO_PATH /
    'feedback_data_validated' /
    'holdout.csv'
)

X_holdout = holdout[feature_columns]

original_paths = {

    '1.0.0':
        REPO_PATH /
        'models' /
        'churn_random_forest.joblib',

    '1.1.0':
        REPO_PATH /
        'candidate_artifacts' /
        'churn_random_forest_v1.1.0.joblib'
}


# Validate registered models before assigning aliases

for item in registry_versions:

    registry_uri = (

        f"models:/{REGISTERED_MODEL_NAME}/"

        f"{item['registry_version']}"
    )

    registered_model = mlflow.sklearn.load_model(
        registry_uri
    )

    original_model = joblib.load(

        original_paths[
            item['project_model_version']
        ]
    )

    assert np.array_equal(

        original_model.predict(X_holdout),

        registered_model.predict(X_holdout)
    )

    assert np.array_equal(

        original_model.predict_proba(X_holdout),

        registered_model.predict_proba(X_holdout)
    )

    print(
        'Registry model validation:',
        item['project_model_version'],
        'PASSED'
    )


# Assign aliases

for item in registry_versions:

    client.set_registered_model_alias(

        name=REGISTERED_MODEL_NAME,

        alias=item['alias'],

        version=item['registry_version']
    )


# Validate aliases and predictions

for item in registry_versions:

    alias = item['alias']

    alias_version = client.get_model_version_by_alias(

        REGISTERED_MODEL_NAME,

        alias
    )

    assert str(alias_version.version) == (
        item['registry_version']
    )

    alias_model = mlflow.sklearn.load_model(

        f'models:/{REGISTERED_MODEL_NAME}@{alias}'
    )

    original_model = joblib.load(

        original_paths[
            item['project_model_version']
        ]
    )

    assert np.array_equal(

        original_model.predict(X_holdout),

        alias_model.predict(X_holdout)
    )

    assert np.array_equal(

        original_model.predict_proba(X_holdout),

        alias_model.predict_proba(X_holdout)
    )

    print(
        'Alias:',
        alias,
        '| Registry version:',
        alias_version.version,
        '| Validation: PASSED'
    )


# Save registry report

registry_report = {

    'registered_model_name':
        REGISTERED_MODEL_NAME,

    'versions': registry_versions,

    'validation_sample_size': len(X_holdout),

    'all_registry_checks_passed': True,

    'current_production_model_version': '1.0.0',

    'candidate_model_version': '1.1.0',

    'candidate_approved_for_staging': True,

    'automatic_production_deployment': False
}

registry_report_path = (

    COMPARISON_PATH /

    'mlflow_registry_report.json'
)

with open(
    registry_report_path,
    'w',
    encoding='utf-8'
) as file:

    json.dump(
        registry_report,
        file,
        indent=4,
        ensure_ascii=False
    )

print('\nRegistry report saved:', registry_report_path)

print('Model Registry validation: PASSED')
