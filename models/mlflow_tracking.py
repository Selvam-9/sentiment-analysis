"""DECOMMISSIONED MODULE.

This module is no longer part of the sentiment analysis pipeline. MLflow has
been removed from the project to keep dependencies light. Metrics are now
emitted to the console and ``logs/app.log`` via the configured logger instead
of being tracked through MLflow.

Nothing in ``train.py``, ``app.py``, or ``pages/page1.py`` imports this module.
It is retained only for historical reference and should not be wired back into
the pipeline.
"""

import mlflow
import mlflow.keras


from logs.logger import logger

MLFLOW_EXPERIMENT_NAME = (
    "Sentiment_Analysis"
)


def setup_mlflow():

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    logger.info(f"MLflow Experiment Set: " f"{MLFLOW_EXPERIMENT_NAME}")


def start_run(run_name):

    logger.info(f"Starting MLflow Run: {run_name}")

    return mlflow.start_run(run_name=run_name)


def log_parameters(params):

    mlflow.log_params(params)

    logger.info(f"Parameters Logged: {params}")


def log_metrics(metrics):

    mlflow.log_metrics(metrics)

    logger.info(f"Metrics Logged: {metrics}")


def log_model(model, model_name):

    mlflow.keras.log_model(model, model_name)

    logger.info(f"Model Logged: {model_name}")


def end_run():

    mlflow.end_run()

    logger.info("MLflow Run Finished")
