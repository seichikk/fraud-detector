import asyncio
import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

import mlflow
import mlflow.sklearn
import pandas as pd
import structlog
from mlflow import MlflowClient
from opentelemetry import trace

from fraud_detector.core.config import Settings
from fraud_detector.schemas.tasks import Transaction

logger = structlog.stdlib.get_logger(__name__)
tracer = trace.get_tracer(__name__)

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")


class Predictor(Protocol):
    version: str

    def predict(self, transaction: Transaction) -> float: ...


@dataclass
class MlflowPredictor:
    model: Any
    version: str
    inference_seconds: float

    def predict(self, transaction: Transaction) -> float:
        time.sleep(self.inference_seconds)
        frame = pd.DataFrame([transaction.model_dump(by_alias=True)])
        return float(self.model.predict_proba(frame)[0, 1])


def model_uri(settings: Settings) -> str:
    return f"models:/{settings.mlflow_model_name}@{settings.mlflow_model_alias}"


def _load_once(settings: Settings) -> MlflowPredictor:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    version = client.get_model_version_by_alias(
        settings.mlflow_model_name, settings.mlflow_model_alias
    ).version
    model = mlflow.sklearn.load_model(model_uri(settings))
    return MlflowPredictor(
        model=model, version=str(version), inference_seconds=settings.inference_seconds
    )


async def load_predictor(settings: Settings) -> MlflowPredictor:
    uri = model_uri(settings)
    model = {"model_name": settings.mlflow_model_name, "model_alias": settings.mlflow_model_alias}
    with tracer.start_as_current_span(
        "model.load",
        attributes={
            "ml.model.name": settings.mlflow_model_name,
            "ml.model.alias": settings.mlflow_model_alias,
        },
    ) as span:
        for attempt in range(1, settings.model_load_attempts + 1):
            try:
                predictor = await asyncio.to_thread(_load_once, settings)
            except Exception as exc:
                span.add_event("load_failed", {"attempt": attempt, "error": type(exc).__name__})
                if attempt == settings.model_load_attempts:
                    logger.error(
                        "модель так и не загрузилась, воркер не сможет считать задачи",
                        _event="model.load_failed",
                        **model,
                        attempts=attempt,
                        exc_info=exc,
                    )
                    raise RuntimeError(f"Не удалось загрузить модель {uri}") from exc
                logger.warning(
                    "не удалось загрузить модель, повторю",
                    _event="model.load_retry",
                    **model,
                    attempt=attempt,
                    max_attempts=settings.model_load_attempts,
                    error=str(exc),
                )
                await asyncio.sleep(settings.model_load_retry_seconds)
            else:
                span.set_attribute("ml.model.version", predictor.version)
                logger.info(
                    "модель загружена",
                    _event="model.loaded",
                    **model,
                    model_version=predictor.version,
                    model_uri=uri,
                    attempt=attempt,
                )
                return predictor
    raise RuntimeError(f"Не удалось загрузить модель {uri}")
