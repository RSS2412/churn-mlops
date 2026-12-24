
import json
import hashlib
import tempfile

from pathlib import Path
from importlib.metadata import version

import joblib
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from mlflow import MlflowClient


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

REPO_PATH = Path('/content/churn_mlops')

MLFLOW_ROOT = Path('/content/mlflow_tracking')

DB_PATH = MLFLOW_ROOT / 'mlflow.db'

COMPARISON_PATH = REPO_PATH / 'model_comparison'

CANDIDATE_PATH = REPO_PATH / 'candidate_artifacts'

TRACKING_URI = f'sqlite:///{DB_PATH}'

EXPERIMENT_NAME = 'Churn Prediction - Model Update'

EXPERIMENT_ARTIFACT_PATH = (
    MLFLOW_ROOT / 'artifacts' / 'model_update'
)

mlflow.set_tracking_uri(TRACKING_URI)

mlflow.set_registry_uri(TRACKING_URI)

client = MlflowClient()


def read_json(path):

    with open(path, encoding='utf-8') as file:

        return json.load(file)


def file_md5(path):

    hasher = hashlib.md5()

    with open(path, 'rb') as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b''
        ):

            hasher.update(chunk)

    return hasher.hexdigest()


# --------------------------------------------------
# 2. Load reports and evaluation data
# --------------------------------------------------

comparison_report = read_json(
    COMPARISON_PATH / 'model_comparison_report.json'
)

training_report = read_json(
    REPO_PATH / 'reports' / 'training_report.json'
)

candidate_report = read_json(
    CANDIDATE_PATH / 'candidate_training_report.json'
)

feature_columns = (
    training_report['data']['feature_columns']
)

holdout = pd.read_csv(
    REPO_PATH /
    'feedback_data_validated' /
    'holdout.csv'
)

X_holdout = holdout[feature_columns]

assert comparison_report['promotion_approved']

assert len(X_holdout) == 563


# --------------------------------------------------
# 3. Create experiment
# --------------------------------------------------

experiment = client.get_experiment_by_name(
    EXPERIMENT_NAME
)

if experiment is None:

    EXPERIMENT_ARTIFACT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    experiment_id = client.create_experiment(
        name=EXPERIMENT_NAME,

        artifact_location=(
            EXPERIMENT_ARTIFACT_PATH.as_uri()
        )
    )

else:

    experiment_id = experiment.experiment_id

    existing_runs = client.search_runs(
        experiment_ids=[experiment_id]
    )

    assert not existing_runs, (
        'Comparison runs already exist. '
        'Do not create duplicate runs.'
    )

print('Experiment name:', EXPERIMENT_NAME)

print('Experiment ID:', experiment_id)


# --------------------------------------------------
# 4. Model specifications
# --------------------------------------------------

model_specs = [

    {
        'run_name': 'Baseline_Holdout_v1.0.0',

        'model_version': '1.0.0',

        'role': 'champion',

        'model_status': 'CURRENT',

        'train_size': 4504,

        'feedback_size': 0,

        'model_path':
            REPO_PATH /
            'models' /
            'churn_random_forest.joblib',

        'training_report_path':
            REPO_PATH /
            'reports' /
            'training_report.json',

        'expected_md5':
            comparison_report['baseline_model_md5'],

        'metrics':
            comparison_report['baseline_metrics'],

        'confusion_matrix':
            comparison_report['baseline_confusion_matrix']
    },

    {
        'run_name': 'Candidate_Holdout_v1.1.0',

        'model_version': '1.1.0',

        'role': 'challenger',

        'model_status': 'APPROVED',

        'train_size': 5067,

        'feedback_size': 563,

        'model_path':
            CANDIDATE_PATH /
            'churn_random_forest_v1.1.0.joblib',

        'training_report_path':
            CANDIDATE_PATH /
            'candidate_training_report.json',

        'expected_md5':
            comparison_report['candidate_model_md5'],

        'metrics':
            comparison_report['candidate_metrics'],

        'confusion_matrix':
            comparison_report['candidate_confusion_matrix']
    }
]


metric_names = {

    'Accuracy': 'holdout_accuracy',

    'Precision': 'holdout_precision',

    'Recall': 'holdout_recall',

    'F1-score': 'holdout_f1',

    'ROC-AUC': 'holdout_roc_auc',

    'Average Precision': 'holdout_average_precision'
}


# --------------------------------------------------
# 5. Model environment
# --------------------------------------------------

model_requirements = [

    f'{package}=={version(package)}'

    for package in [

        'mlflow',

        'scikit-learn',

        'imbalanced-learn',

        'pandas',

        'numpy',

        'joblib',

        'scipy',

        'cloudpickle',

        'threadpoolctl'
    ]
]

registered_runs = []


# --------------------------------------------------
# 6. Register comparison runs
# --------------------------------------------------

for spec in model_specs:

    model_path = spec['model_path']

    assert model_path.is_file()

    assert file_md5(model_path) == spec['expected_md5']

    model = joblib.load(model_path)

    rf = model.named_steps['model']

    assert len(rf.estimators_) == 150

    assert (
        model.named_steps['preprocess'].n_features_in_
        == 18
    )

    with mlflow.start_run(

        experiment_id=experiment_id,

        run_name=spec['run_name']

    ) as run:

        run_id = run.info.run_id

        print('\nRegistering:', spec['run_name'])

        print('Run ID:', run_id)


        # Model hyperparameters

        mlflow.log_params({

            f'rf_{key}': str(value)

            for key, value in rf.get_params().items()
        })


        # Dataset parameters

        mlflow.log_params({

            'model_version': spec['model_version'],

            'train_size': spec['train_size'],

            'feedback_size': spec['feedback_size'],

            'holdout_size': len(X_holdout),

            'feature_count': len(feature_columns),

            'target': 'Churn',

            'positive_class': 1,

            'evaluation_dataset': 'holdout.csv',

            'primary_metric': 'F1-score',

            'data_commit':
                comparison_report['data_commit'],

            'holdout_md5':
                comparison_report[
                    'evaluation_dataset'
                ]['md5'],

            'model_md5': spec['expected_md5']
        })


        # Quality metrics

        mlflow.log_metrics({

            metric_names[key]: float(value)

            for key, value in spec['metrics'].items()
        })


        # Confusion matrix

        mlflow.log_metrics({

            f'holdout_{key.lower()}': float(value)

            for key, value in
            spec['confusion_matrix'].items()
        })


        # Run tags

        mlflow.set_tags({

            'project_model_version':
                spec['model_version'],

            'model_role': spec['role'],

            'model_status': spec['model_status'],

            'evaluation_type':
                'historical_holdout_comparison',

            'promotion_policy_version':
                comparison_report[
                    'promotion_policy_version'
                ],

            'automatic_production_deployment':
                'false'
        })


        # Original model and reports

        mlflow.log_artifact(
            str(model_path),
            artifact_path='original_model'
        )

        mlflow.log_artifact(
            str(spec['training_report_path']),
            artifact_path='reports'
        )

        mlflow.log_artifacts(
            str(COMPARISON_PATH),
            artifact_path='comparison'
        )


        # Standard MLflow Model packaging

        with tempfile.TemporaryDirectory() as temp_dir:

            package_path = (
                Path(temp_dir) / 'model'
            )

            mlflow.sklearn.save_model(

                sk_model=model,

                path=str(package_path),

                serialization_format='cloudpickle',

                pip_requirements=model_requirements
            )

            assert (
                package_path / 'MLmodel'
            ).is_file()


            # Check packaged model before logging

            restored_model = mlflow.sklearn.load_model(
                str(package_path)
            )

            original_predictions = model.predict(
                X_holdout
            )

            restored_predictions = restored_model.predict(
                X_holdout
            )

            original_probabilities = model.predict_proba(
                X_holdout
            )

            restored_probabilities = restored_model.predict_proba(
                X_holdout
            )

            assert np.array_equal(
                original_predictions,
                restored_predictions
            )

            assert np.array_equal(
                original_probabilities,
                restored_probabilities
            )

            mlflow.log_artifacts(
                str(package_path),
                artifact_path='mlflow_model'
            )

        mlflow.set_tag(
            'model_packaging_validation',
            'PASSED'
        )

        registered_runs.append({

            'run_id': run_id,

            'run_name': spec['run_name'],

            'model_version': spec['model_version'],

            'model_role': spec['role'],

            'model_status': spec['model_status'],

            'model_md5': spec['expected_md5'],

            'holdout_f1':
                spec['metrics']['F1-score'],

            'model_uri':
                f'runs:/{run_id}/mlflow_model'
        })

        print('Model packaging: PASSED')

        print('Holdout F1:', spec['metrics']['F1-score'])


# --------------------------------------------------
# 7. Save registration report
# --------------------------------------------------

registration_report = {

    'mlflow_version': mlflow.__version__,

    'tracking_uri': TRACKING_URI,

    'experiment_name': EXPERIMENT_NAME,

    'experiment_id': experiment_id,

    'runs': registered_runs
}

report_path = (
    COMPARISON_PATH /
    'mlflow_registration_report.json'
)

with open(
    report_path,
    'w',
    encoding='utf-8'
) as file:

    json.dump(
        registration_report,
        file,
        indent=4,
        ensure_ascii=False
    )

print('\nRegistration report saved:', report_path)

print('Registered comparison runs:', len(registered_runs))

print('Comparison registration: PASSED')
