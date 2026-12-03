# Predictive Maintenance Retraining Pipeline on Cloud Composer

An Apache Airflow pipeline on Google Cloud Composer that retrains the predictive maintenance model from my [Cloud Run lab](https://github.com/jaira26/predictive-maintenance-cloudrun) and [GKE lab](https://github.com/jaira26/predictive-maintenance-gke) on a schedule, validates the data first, and only promotes a new model if it passes a quality gate.

Built for the Cloud Composer lab of the MLOps course at Northeastern University. The lab's introductory DAG (a BashOperator and a PythonOperator) is extended into a full ML retraining pipeline.

## What this lab adds

- **Data sensor:** waits for the training CSV to exist in Cloud Storage before doing any work
- **Data validation:** schema, nulls, product types, value ranges, label values, and failure rate are checked; bad data stops the run
- **Retraining:** the same random forest and engineered features used by the deployed API
- **Quality gate with branching:** a new model is published only if F1 and recall clear thresholds and F1 does not drop more than 0.02 against the current model
- **Model registry in Cloud Storage:** every run writes its own artifacts, and approved models are promoted to `models/latest/` with a version history
- **Runtime parameters:** data file and thresholds can be changed per run from the Airflow UI or CLI, without editing code
- **Unit tests** for validation, training, and gate logic that run locally without Airflow or GCP

## Architecture

~~~
gs://pm-cloudrun-jaira-pm-data/data/ai4i2020.csv
        |
Cloud Composer 3 (Airflow 2.11, us-east1, small)
        |
start -> wait_for_data -> validate_data -> train_model -> quality_gate
                                                              |
                                              publish_model  or  reject_model
                                                              |
                                                      pipeline_summary
        |
gs://pm-cloudrun-jaira-pm-data/runs/<timestamp>/   (every run)
gs://pm-cloudrun-jaira-pm-data/models/latest/      (approved models only)
~~~

| Task | Operator | What it does |
|---|---|---|
| `start` | BashOperator | Logs the run ID, data path, and F1 threshold |
| `wait_for_data` | GCSObjectExistenceSensor | Waits up to 10 minutes for the CSV, in reschedule mode so it does not hold a worker slot |
| `validate_data` | PythonOperator | Runs data checks and writes `validation.json`; no retries, since bad data will not fix itself |
| `train_model` | PythonOperator | Trains the model, writes `model.joblib` and `metrics.json` |
| `quality_gate` | BranchPythonOperator | Compares against thresholds and the current model, writes `gate_decision.json`, picks a branch |
| `publish_model` | PythonOperator | Copies the model and metrics to `models/latest/` and appends to `models/history.json` |
| `reject_model` | PythonOperator | Logs why the model was rejected; `models/latest/` is untouched |
| `pipeline_summary` | PythonOperator | Writes `summary.json`; runs after whichever branch was taken |

The DAG runs `@weekly` with `catchup=False` and `max_active_runs=1`.

## Repository layout

| File | Purpose |
|---|---|
| `dags/pm_retraining_dag.py` | DAG definition, task callables, and runtime parameters |
| `dags/pm_tasks.py` | Validation, training, gate logic, and Cloud Storage helpers |
| `dags/pm_features.py` | Feature engineering, identical to `app/features.py` in the API so training and serving cannot drift |
| `scripts/make_bad_data.py` | Creates a corrupted copy of the dataset to test validation |
| `tests/test_pm_tasks.py` | 8 unit tests on synthetic data |

Pipeline logic is kept in plain functions separate from Airflow and Cloud Storage, so it can be tested on a laptop in seconds.

## Runtime parameters

| Parameter | Default | Purpose |
|---|---|---|
| `data_bucket` | `pm-cloudrun-jaira-pm-data` | Bucket holding data and models |
| `data_object` | `data/ai4i2020.csv` | Training file |
| `f1_threshold` | 0.80 | Minimum F1 on the failure class |
| `recall_threshold` | 0.75 | Minimum recall on the failure class |
| `max_f1_drop` | 0.02 | Largest allowed F1 drop vs the current model |

## Results

The DAG was triggered three times to exercise each path through the pipeline. Test set: 2,000 rows (stratified 80/20 split), 68 failures.

| Run | Parameters | Outcome | F1 | Recall | Published |
|---|---|---|---|---|---|
| `run1_default` | defaults | Success, published | 0.8819 | 0.8235 | Yes |
| `run2_f1_095` | `f1_threshold: 0.95` | Success, rejected by gate | 0.8819 | 0.8235 | No |
| `run3_bad_data` | `data_object: data/ai4i2020_bad.csv` | Failed at validation | n/a | n/a | No |

### Run 1: default parameters

Validation passed (10,000 rows, failure rate 3.39%, no nulls or out-of-range values). The model scored precision 0.9492, recall 0.8235, F1 0.8819, matching the model deployed in the Cloud Run and GKE labs. With no existing model to compare against, the gate passed, `publish_model` ran, and `reject_model` was skipped.

### Run 2: raised F1 threshold

Same data and model, but with the F1 threshold raised to 0.95. The gate returned `F1 0.8819 below threshold 0.95`, so the `reject_model` branch ran and `publish_model` was skipped. `models/latest/` and `models/history.json` were left unchanged. The run still succeeds: rejecting a model is a normal outcome, not an error.

### Run 3: corrupted data

`scripts/make_bad_data.py` blanked 50 tool wear values and set 50 air temperatures to 1000 K. Validation caught both problems and stopped the pipeline before training:

~~~
Null values found: {'Tool wear [min]': 50}; Values outside expected ranges: {'Air temperature [K]': 50}
~~~

All downstream tasks were marked `upstream_failed`. Only `validation.json` was written for this run, recording the error, so a failed run still leaves a record of why it failed.

### Files written

~~~
gs://pm-cloudrun-jaira-pm-data/
  runs/20261203T231039/   validation, metrics, model, gate_decision, summary   (run 1)
  runs/20261203T231544/   validation, metrics, model, gate_decision, summary   (run 2)
  runs/20261203T231941/   validation                                           (run 3)
  models/latest/          model.joblib, metrics.json                           (from run 1)
  models/history.json     one entry: version 20261203T231039, F1 0.8819
~~~

## Design decisions

- **Validation fails loudly, rejection does not.** Bad data raises an error and fails the run, because something upstream is broken and someone should look. A model that misses the bar is a normal outcome, so the run succeeds and records the reasons.
- **Champion comparison, not just fixed thresholds.** A model can clear 0.80 F1 and still be worse than what is already deployed. The `max_f1_drop` check prevents a silent regression.
- **Every run is kept.** Artifacts go to a timestamped folder whether or not the model is published, so any run can be audited or rolled back to.
- **Shared feature code.** `pm_features.py` is the same module the API uses, which avoids training-serving skew.
- **Reschedule-mode sensor.** The sensor releases its worker slot between checks, which matters on a small environment.

## Reproduce

Prerequisites: gcloud CLI, a GCP project with billing, and Python 3.

Run the unit tests locally:

~~~
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
~~~

Set up data and a service account:

~~~
gcloud services enable composer.googleapis.com
gcloud storage buckets create gs://pm-cloudrun-jaira-pm-data --location=us-east1
gcloud storage cp data/ai4i2020.csv gs://pm-cloudrun-jaira-pm-data/data/ai4i2020.csv
python scripts/make_bad_data.py data/ai4i2020.csv data/ai4i2020_bad.csv
gcloud storage cp data/ai4i2020_bad.csv gs://pm-cloudrun-jaira-pm-data/data/ai4i2020_bad.csv

gcloud iam service-accounts create composer-sa
gcloud projects add-iam-policy-binding pm-cloudrun-jaira --member=serviceAccount:composer-sa@pm-cloudrun-jaira.iam.gserviceaccount.com --role=roles/composer.worker
gcloud projects add-iam-policy-binding pm-cloudrun-jaira --member=serviceAccount:composer-sa@pm-cloudrun-jaira.iam.gserviceaccount.com --role=roles/storage.objectAdmin
~~~

Create the environment (about 25 minutes) and deploy the DAG:

~~~
gcloud composer environments create pm-composer --location=us-east1 --image-version=composer-3-airflow-2.11.1-build.29 --environment-size=small --service-account=composer-sa@pm-cloudrun-jaira.iam.gserviceaccount.com
gcloud composer environments update pm-composer --location=us-east1 --update-pypi-package="scikit-learn==1.9.1"
gcloud composer environments describe pm-composer --location=us-east1 --format="value(config.dagGcsPrefix)"
gcloud storage cp dags/*.py <dagGcsPrefix>/
~~~

Trigger the three runs:

~~~
gcloud composer environments run pm-composer --location=us-east1 dags trigger -- pm_retraining_pipeline -r run1_default
gcloud composer environments run pm-composer --location=us-east1 dags trigger -- pm_retraining_pipeline -r run2_f1_095 -c '{"f1_threshold": 0.95}'
gcloud composer environments run pm-composer --location=us-east1 dags trigger -- pm_retraining_pipeline -r run3_bad_data -c '{"data_object": "data/ai4i2020_bad.csv"}'
~~~

Cleanup (the environment bills hourly while it exists, and its bucket is not deleted with it):

~~~
gcloud composer environments delete pm-composer --location=us-east1
gcloud storage rm -r gs://<environment bucket>
~~~

The environment and its bucket were deleted after the lab to stop billing. The data bucket with the run artifacts and the published model was kept.

## Author

Jairaghavendra Sridhar, MS Data Analytics Engineering, Northeastern University
[GitHub](https://github.com/jaira26) | [LinkedIn](https://www.linkedin.com/in/jairaghavendrasridhar26)
