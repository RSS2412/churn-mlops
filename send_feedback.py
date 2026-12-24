import json
import sys
import urllib.request

from pathlib import Path
from datetime import datetime, timezone


BASE_DIR = Path(__file__).resolve().parent

API_URL = 'http://churn-api:8000'

SOURCE_FILE = (
    BASE_DIR / 'feedback_data' / 'feedback_requests.jsonl'
)

RESULT_FILE = (
    BASE_DIR / 'feedback_data' / 'feedback_experiment.jsonl'
)

EXPECTED_MODEL_VERSION = '1.0.0'


def post_json(endpoint, payload):

    request = urllib.request.Request(
        url=f'{API_URL}{endpoint}',
        data=json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False
        ).encode('utf-8'),
        headers={
            'Content-Type': 'application/json'
        },
        method='POST'
    )

    with urllib.request.urlopen(
        request,
        timeout=30
    ) as response:

        return json.loads(
            response.read().decode('utf-8')
        )


def save_result(record):

    with open(
        RESULT_FILE,
        'a',
        encoding='utf-8'
    ) as file:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False
            ) + '\n'
        )


def main():

    with open(
        SOURCE_FILE,
        encoding='utf-8'
    ) as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if len(records) != 563:
        raise ValueError('Unexpected source size')

    completed = set()
    request_ids = {}

    # Restore experiment progress
    if RESULT_FILE.exists():

        with open(
            RESULT_FILE,
            encoding='utf-8'
        ) as file:

            for line in file:

                record = json.loads(line)

                index = record['source_index']

                request_ids[index] = record['request_id']

                if record['stage'] == 'feedback':
                    completed.add(index)

    limit = (
        int(sys.argv[1])
        if len(sys.argv) > 1
        else len(records)
    )

    print('Source records:', len(records))
    print('Already completed:', len(completed))
    print('New records limit:', limit)

    successful = 0

    for index, record in enumerate(records):

        if index in completed:
            continue

        if successful >= limit:
            break

        try:

            actual_churn = record['actual_churn']

            if index in request_ids:

                request_id = request_ids[index]

            else:

                # Send features without target
                prediction = post_json(
                    '/predict',
                    record['features']
                )

                if (
                    prediction['model_version']
                    != EXPECTED_MODEL_VERSION
                ):
                    raise ValueError(
                        'Unexpected model version'
                    )

                request_id = prediction['request_id']

                save_result({
                    'source_index': index,
                    'stage': 'prediction',
                    'request_id': request_id,
                    'model_version': prediction['model_version'],
                    'prediction': prediction['prediction'],
                    'churn_probability': prediction[
                        'churn_probability'
                    ]
                })

                request_ids[index] = request_id

            # Send known target
            feedback = post_json(
                '/feedback',
                {
                    'request_id': request_id,
                    'actual_churn': actual_churn
                }
            )

            if feedback['status'] not in (
                'accepted',
                'already_received'
            ):
                raise ValueError(
                    'Unexpected feedback status'
                )

            if (
                feedback['request_id'] != request_id
                or feedback['actual_churn'] != actual_churn
            ):
                raise ValueError(
                    'Feedback response mismatch'
                )

            save_result({
                'source_index': index,
                'stage': 'feedback',
                'request_id': request_id,
                'actual_churn': actual_churn,
                'status': feedback['status'],
                'timestamp': datetime.now(
                    timezone.utc
                ).isoformat()
            })

            successful += 1
            completed.add(index)

            if successful % 50 == 0 or successful == limit:

                print(
                    f'Progress: {len(completed)}/{len(records)}',
                    flush=True
                )

        except Exception as error:

            print(
                f'ERROR at source index {index}: {error}',
                flush=True
            )

            raise

    print('\nExperiment results')
    print('New successful records:', successful)
    print('Total completed:', len(completed))
    print('Remaining:', len(records) - len(completed))
    print('Result file:', RESULT_FILE)


if __name__ == '__main__':
    main()