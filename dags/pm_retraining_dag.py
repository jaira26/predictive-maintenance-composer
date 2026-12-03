"""Predictive maintenance retraining pipeline on Cloud Composer.

Extends the lab's introductory DAG (BashOperator + PythonOperator) into a
scheduled ML retraining pipeline for the AI4I 2020 machine failure model
deployed in the Cloud Run and GKE labs:

    start -> wait_for_data -> validate_data -> train_model -> quality_gate
          -> publish_model | reject_model -> pipeline_summary

Every run writes its artifacts to gs://<bucket>/runs/<run timestamp>/.
Models that pass the quality gate are promoted to gs://<bucket>/models/latest/.
"""
import io
from datetime import datetime, timedelta

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.providers.google.cloud.sensors.gcs import GCSObjectExistenceSensor
from airflow.utils.trigger_rule import TriggerRule

import pm_tasks

DATA_BUCKET = "pm-cloudrun-jaira-pm-data"
DATA_OBJECT = "data/ai4i2020.csv"


def _run_prefix(context):
    return f"runs/{context['ts_nodash']}"


def validate_data(**context):
    p = context["params"]
    df = pm_tasks.read_csv_gcs(p["data_bucket"], p["data_object"])
    try:
        report = pm_tasks.validate_dataframe(df)
    except pm_tasks.DataValidationError as err:
        pm_tasks.write_json_gcs(
            p["data_bucket"],
            f"{_run_prefix(context)}/validation.json",
            {"passed": False, "error": str(err), "rows": int(len(df))},
        )
        raise
    pm_tasks.write_json_gcs(p["data_bucket"], f"{_run_prefix(context)}/validation.json", report)
    print("Validation passed:", report)
    return report


def train_model(**context):
    import joblib

    p = context["params"]
    df = pm_tasks.read_csv_gcs(p["data_bucket"], p["data_object"])
    model, metrics = pm_tasks.train_and_evaluate(df)
    metrics["run_id"] = context["run_id"]
    metrics["trained_at"] = context["ts"]
    metrics["data_object"] = p["data_object"]

    buf = io.BytesIO()
    joblib.dump(model, buf)
    prefix = _run_prefix(context)
    pm_tasks.upload_bytes_gcs(p["data_bucket"], f"{prefix}/model.joblib", buf.getvalue())
    pm_tasks.write_json_gcs(p["data_bucket"], f"{prefix}/metrics.json", metrics)
    print("Training metrics:", metrics)
    return metrics


def quality_gate(**context):
    p = context["params"]
    ti = context["ti"]
    metrics = ti.xcom_pull(task_ids="train_model")
    champion = pm_tasks.read_json_gcs(p["data_bucket"], "models/latest/metrics.json")
    passed, reasons = pm_tasks.gate_decision(
        metrics,
        champion,
        f1_threshold=float(p["f1_threshold"]),
        recall_threshold=float(p["recall_threshold"]),
        max_f1_drop=float(p["max_f1_drop"]),
    )
    decision = {
        "passed": passed,
        "reasons": reasons,
        "candidate_f1": metrics["f1"],
        "candidate_recall": metrics["recall"],
        "champion_f1": champion["f1"] if champion else None,
        "thresholds": {
            "f1": p["f1_threshold"],
            "recall": p["recall_threshold"],
            "max_f1_drop": p["max_f1_drop"],
        },
    }
    pm_tasks.write_json_gcs(p["data_bucket"], f"{_run_prefix(context)}/gate_decision.json", decision)
    ti.xcom_push(key="decision", value=decision)
    print("Gate decision:", decision)
    return "publish_model" if passed else "reject_model"


def publish_model(**context):
    p = context["params"]
    bucket = p["data_bucket"]
    prefix = _run_prefix(context)
    metrics = context["ti"].xcom_pull(task_ids="train_model")

    pm_tasks.copy_gcs(bucket, f"{prefix}/model.joblib", "models/latest/model.joblib")
    pm_tasks.copy_gcs(bucket, f"{prefix}/metrics.json", "models/latest/metrics.json")

    history = pm_tasks.read_json_gcs(bucket, "models/history.json") or []
    history.append({"version": context["ts_nodash"], "f1": metrics["f1"], "recall": metrics["recall"]})
    pm_tasks.write_json_gcs(bucket, "models/history.json", history)
    print(f"Published model version {context['ts_nodash']} to gs://{bucket}/models/latest/")


def reject_model(**context):
    decision = context["ti"].xcom_pull(task_ids="quality_gate", key="decision")
    print("Model rejected; models/latest/ left unchanged.")
    for reason in decision["reasons"]:
        print(" -", reason)


def pipeline_summary(**context):
    ti = context["ti"]
    validation = ti.xcom_pull(task_ids="validate_data")
    metrics = ti.xcom_pull(task_ids="train_model")
    decision = ti.xcom_pull(task_ids="quality_gate", key="decision")
    summary = {
        "run_id": context["run_id"],
        "rows": validation["rows"],
        "failure_rate": validation["failure_rate"],
        "f1": metrics["f1"],
        "recall": metrics["recall"],
        "precision": metrics["precision"],
        "published": decision["passed"],
        "reasons": decision["reasons"],
    }
    pm_tasks.write_json_gcs(
        context["params"]["data_bucket"], f"{_run_prefix(context)}/summary.json", summary
    )
    print("Run summary:", summary)


default_args = {
    "owner": "Jairaghavendra Sridhar",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="pm_retraining_pipeline",
    description="Validate data, retrain, gate on quality, and publish the predictive maintenance model",
    default_args=default_args,
    start_date=datetime(2026, 12, 1),
    schedule="@weekly",
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "predictive-maintenance"],
    params={
        "data_bucket": Param(DATA_BUCKET, type="string"),
        "data_object": Param(DATA_OBJECT, type="string"),
        "f1_threshold": Param(0.80, type="number", minimum=0, maximum=1),
        "recall_threshold": Param(0.75, type="number", minimum=0, maximum=1),
        "max_f1_drop": Param(0.02, type="number", minimum=0, maximum=1),
    },
) as dag:
    start = BashOperator(
        task_id="start",
        bash_command=(
            'echo "Retraining run {{ run_id }} | data: gs://{{ params.data_bucket }}/{{ params.data_object }} '
            '| F1 threshold {{ params.f1_threshold }}"'
        ),
    )

    wait_for_data = GCSObjectExistenceSensor(
        task_id="wait_for_data",
        bucket="{{ params.data_bucket }}",
        object="{{ params.data_object }}",
        mode="reschedule",
        poke_interval=60,
        timeout=600,
    )

    validate = PythonOperator(task_id="validate_data", python_callable=validate_data, retries=0)
    train = PythonOperator(task_id="train_model", python_callable=train_model)
    gate = BranchPythonOperator(task_id="quality_gate", python_callable=quality_gate)
    publish = PythonOperator(task_id="publish_model", python_callable=publish_model)
    reject = PythonOperator(task_id="reject_model", python_callable=reject_model)
    summary = PythonOperator(
        task_id="pipeline_summary",
        python_callable=pipeline_summary,
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
    )

    start >> wait_for_data >> validate >> train >> gate >> [publish, reject] >> summary
