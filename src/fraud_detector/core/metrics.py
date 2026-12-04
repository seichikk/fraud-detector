"""Метрики конвейера. Лейблы только с небольшим числом значений: никаких task_id и trace_id.

Инструменты создаются через глобальный meter. Пока SDK не настроен, это прокси-объекты,
которые ничего не стоят; после setup_telemetry они начинают писать в настоящий MeterProvider.
Границы бакетов гистограмм задаются в core/telemetry.py через View, из конфигурации.
"""

from opentelemetry import metrics

meter = metrics.get_meter("fraud_detector")

API_TASKS = meter.create_counter(
    "fraud.api.tasks",
    unit="{task}",
    description="Задачи, пришедшие в POST /api/v1/tasks, по исходу: accepted или rejected",
)

SOURCE_PUBLISHED = meter.create_counter(
    "fraud.source.published",
    unit="{task}",
    description="Задачи, которые брокер подтвердил источнику",
)
SOURCE_REJECTED = meter.create_counter(
    "fraud.source.rejected",
    unit="{rejection}",
    description="Отказы брокера источнику: nack при reject-publish или нет подтверждения",
)
SOURCE_BACKOFF = meter.create_counter(
    "fraud.source.backoff",
    unit="s",
    description="Суммарное время, которое источник проспал перед повторами",
)
SOURCE_PAUSE = meter.create_gauge(
    "fraud.source.pause",
    unit="s",
    description="Текущая пауза источника после отказа, 0 — публикует без пауз",
)

WORKER_TASKS = meter.create_counter(
    "fraud.worker.tasks",
    unit="{task}",
    description="Попытки обработки по результату: ok, duplicate, error (вернётся), dlq",
)
WORKER_IN_FLIGHT = meter.create_up_down_counter(
    "fraud.worker.in_flight",
    unit="{task}",
    description="Задачи, которые воркер сейчас обрабатывает",
)
WORKER_REDELIVERIES = meter.create_counter(
    "fraud.worker.redeliveries",
    unit="{delivery}",
    description="Повторные доставки: сообщение пришло уже не в первый раз",
)
INFERENCE_DURATION = meter.create_histogram(
    "fraud.inference.duration",
    unit="s",
    description="Длительность inference одной задачи",
)
TASK_DURATION = meter.create_histogram(
    "fraud.task.duration",
    unit="s",
    description="Время задачи от публикации до записанного результата",
)
QUEUE_WAIT = meter.create_histogram(
    "fraud.task.queue_wait",
    unit="s",
    description="Сколько задача ждала в очереди до начала inference",
)
