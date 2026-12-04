import argparse
import asyncio
import uuid
from datetime import UTC, datetime

from opentelemetry import trace

from fraud_detector.core.config import get_settings
from fraud_detector.core.logs import setup_logging
from fraud_detector.core.telemetry import build_resource, load_otel_env_file, setup_telemetry
from fraud_detector.messaging import make_broker, publish_task, tasks_exchange
from fraud_detector.schemas.tasks import TaskMessage, Transaction

tracer = trace.get_tracer(__name__)


async def send(kind: str) -> str:
    settings = get_settings()
    async with make_broker(settings.rabbit_url) as broker:
        with tracer.start_as_current_span(f"send {kind}") as span:
            trace_id = format(span.get_span_context().trace_id, "032x")
            if kind == "garbage":
                await broker.publish(
                    b"{not a json",
                    exchange=tasks_exchange(settings),
                    routing_key=settings.tasks_queue,
                    persist=True,
                )
                print(f"отправлено сообщение не по схеме, trace_id {trace_id}")
                return trace_id

            message = TaskMessage(
                task_id=uuid.uuid4(),
                source="api",
                created_at=datetime.now(UTC),
                transaction=Transaction(
                    step=1,
                    type="TRANSFER",
                    amount=float("inf"),
                    oldbalanceOrg=0,
                    newbalanceOrig=0,
                    oldbalanceDest=0,
                    newbalanceDest=0,
                ),
            )
            span.set_attribute("fraud.task.id", str(message.task_id))
            await publish_task(broker, settings, message)
            print(
                f"отправлена ядовитая задача {message.task_id}, trace_id {trace_id}: "
                "схема верная, модель её не посчитает"
            )
            return trace_id


def main() -> None:
    parser = argparse.ArgumentParser(description="отправка заведомо плохого сообщения в очередь")
    parser.add_argument("--kind", choices=["garbage", "poison"], default="garbage")
    kind = parser.parse_args().kind

    settings = get_settings()
    load_otel_env_file()
    resource = build_resource("fraud-bad-sender")
    setup_logging("WARNING", resource.attributes)
    telemetry = setup_telemetry(settings, resource)
    try:
        asyncio.run(send(kind))
    finally:
        telemetry.shutdown()


if __name__ == "__main__":
    main()
