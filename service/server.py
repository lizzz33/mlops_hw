from __future__ import annotations

import logging
import signal
import threading
import time
import uuid
from concurrent import futures

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from .feature_store import FeatureStore, FeatureStoreError
from .pb import pb2, pb2_grpc
from .sentiment_model import SentimentModel
from .settings import Settings

LOGGER = logging.getLogger(__name__)

INPUT_TEXT = "TEXT"
OUTPUT_LABEL = "PREDICTED_LABEL"
OUTPUT_PROBABILITIES = "PROBABILITIES"

# Префикс ссылки на признак в базе: "@<id>" заменяется текстом из базы
FEATURE_PREFIX = "@"

ALL_OUTPUTS = (OUTPUT_LABEL, OUTPUT_PROBABILITIES)


class OipHealthServicer(health.HealthServicer):
    """grpc.health.v1.Health для родных gRPC-проб Kubernetes.

    ``service=""`` (livenessProbe) — процесс жив, отвечает сразу после старта;
    ``service=<model_name>`` (readinessProbe) — SERVING только когда модель
    загружена. Семантика повторяет ServerLive/ServerReady из контракта OIP.
    """

    def __init__(self, model: SentimentModel, settings: Settings) -> None:
        super().__init__()
        self._model = model
        self._settings = settings

    def Check(self, request, context) -> health_pb2.HealthCheckResponse:
        status = health_pb2.HealthCheckResponse
        if request.service == "":
            return status(status=status.SERVING)
        if request.service == self._settings.model_name:
            state = status.SERVING if self._model.is_ready() else status.NOT_SERVING
            return status(status=state)
        context.abort(
            grpc.StatusCode.NOT_FOUND,
            f"сервис {request.service!r} неизвестен; доступны '' (процесс) и "
            f"'{self._settings.model_name}' (модель)",
        )


class InferenceServicer(pb2_grpc.GRPCInferenceServiceServicer):
    def __init__(
        self,
        model: SentimentModel,
        settings: Settings,
        feature_store: FeatureStore | None = None,
    ) -> None:
        self._model = model
        self._settings = settings
        if feature_store is None and settings.feature_store_enabled:
            feature_store = FeatureStore.from_settings(settings)
        self._store = feature_store
        if self._store is not None:
            LOGGER.info("База признаков настроена: ссылки '%s<id>' разрешаются из БД", FEATURE_PREFIX)

    def ServerLive(self, request, context) -> pb2.ServerLiveResponse:
        return pb2.ServerLiveResponse(live=True)

    def ServerReady(self, request, context) -> pb2.ServerReadyResponse:
        return pb2.ServerReadyResponse(ready=self._model.is_ready())

    def ModelReady(self, request, context) -> pb2.ModelReadyResponse:
        return pb2.ModelReadyResponse(
            ready=self._is_our_model(request.name) and self._model.is_ready()
        )

    def ServerMetadata(self, request, context) -> pb2.ServerMetadataResponse:
        return pb2.ServerMetadataResponse(
            name=self._settings.server_name,
            version=self._settings.server_version,
            extensions=[],
        )

    def ModelMetadata(self, request, context) -> pb2.ModelMetadataResponse:
        if not self._is_our_model(request.name):
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"модель '{request.name}' не найдена; обслуживается '{self._settings.model_name}'",
            )
        labels = self._model.labels()
        if not labels:
            context.abort(
                grpc.StatusCode.UNAVAILABLE,
                self._not_ready_message(),
            )
        tensor = pb2.ModelMetadataResponse.TensorMetadata
        return pb2.ModelMetadataResponse(
            name=self._settings.model_name,
            versions=[self._settings.model_version],
            platform="onnxruntime_onnx",
            inputs=[tensor(name=INPUT_TEXT, datatype="BYTES", shape=[-1, 1])],
            outputs=[
                tensor(name=OUTPUT_LABEL, datatype="BYTES", shape=[-1, 1]),
                tensor(
                    name=OUTPUT_PROBABILITIES,
                    datatype="FP32",
                    shape=[-1, len(labels)],
                ),
            ],
            properties=self._metadata_properties(labels),
        )

    def ModelInfer(self, request, context) -> pb2.ModelInferResponse:
        started = time.perf_counter()
        if not self._is_our_model(request.model_name):
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"модель '{request.model_name}' не найдена; обслуживается '{self._settings.model_name}'",
            )
        if not self._model.is_ready():
            context.abort(grpc.StatusCode.UNAVAILABLE, self._not_ready_message())

        texts = self._parse_inputs(request, context)
        texts = self._resolve_features(texts, context)
        requested_outputs = self._parse_requested_outputs(request, context)

        try:
            labels, probabilities = self._model.predict(texts)
        except Exception:  # noqa: BLE001
            LOGGER.exception("Инференс завершился ошибкой")
            context.abort(grpc.StatusCode.INTERNAL, "ошибка выполнения инференса")

        outputs = []
        if OUTPUT_LABEL in requested_outputs:
            outputs.append(
                pb2.ModelInferResponse.InferOutputTensor(
                    name=OUTPUT_LABEL,
                    datatype="BYTES",
                    shape=[len(texts), 1],
                    contents=pb2.InferTensorContents(
                        bytes_contents=[label.encode("utf-8") for label in labels]
                    ),
                )
            )
        if OUTPUT_PROBABILITIES in requested_outputs:
            flat = [p for row in probabilities for p in row]
            outputs.append(
                pb2.ModelInferResponse.InferOutputTensor(
                    name=OUTPUT_PROBABILITIES,
                    datatype="FP32",
                    shape=[len(texts), len(probabilities[0])],
                    contents=pb2.InferTensorContents(fp32_contents=flat),
                )
            )

        LOGGER.info(
            "ModelInfer: batch=%d, %.1f ms",
            len(texts),
            (time.perf_counter() - started) * 1000,
        )
        return pb2.ModelInferResponse(
            model_name=self._settings.model_name,
            model_version=self._settings.model_version,
            id=request.id or uuid.uuid4().hex[:16],
            outputs=outputs,
        )

    def _is_our_model(self, name: str) -> bool:
        return name in ("", self._settings.model_name)

    def _metadata_properties(self, labels: list[str]) -> dict[str, str]:
        properties = {"labels": ",".join(labels)}
        if self._store is not None:
            properties["feature_store"] = (
                f"{FEATURE_PREFIX}<id> разрешается из базы признаков"
            )
        return properties

    def _resolve_features(self, texts: list[str], context) -> list[str]:
        """Заменить ссылки ``@<id>`` текстами из базы признаков."""
        refs = [
            (i, text[len(FEATURE_PREFIX) :])
            for i, text in enumerate(texts)
            if text.startswith(FEATURE_PREFIX)
        ]
        if not refs:
            return texts
        if self._store is None:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"ссылки '{FEATURE_PREFIX}<id>' не поддерживаются: база признаков "
                "не настроена (DB_HOST/DB_NAME/DB_USER/DB_PASSWORD)",
            )
        ids = [feature_id for _, feature_id in refs]
        if any(not feature_id for feature_id in ids):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"пустой идентификатор признака в {FEATURE_PREFIX!r}+id",
            )
        try:
            found = self._store.resolve(ids)
        except FeatureStoreError as exc:
            context.abort(
                grpc.StatusCode.UNAVAILABLE,
                f"база признаков недоступна: {exc}",
            )
        missing = [feature_id for feature_id in ids if feature_id not in found]
        if missing:
            context.abort(
                grpc.StatusCode.NOT_FOUND,
                f"признак(и) не найдены в базе: {', '.join(missing)}",
            )
        resolved = list(texts)
        for i, feature_id in refs:
            resolved[i] = found[feature_id]
        return resolved

    def _not_ready_message(self) -> str:
        error = self._model.load_error()
        if error is not None:
            return f"модель не загрузилась: {error}"
        return "модель ещё загружается, повторите запрос позже"

    def _parse_inputs(self, request: pb2.ModelInferRequest, context) -> list[str]:
        if request.raw_input_contents:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "raw_input_contents не поддерживается: передайте текст в "
                f"inputs[0].contents.bytes_contents (тензор '{INPUT_TEXT}')",
            )
        if len(request.inputs) != 1:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"ожидается ровно один входной тензор '{INPUT_TEXT}', получено {len(request.inputs)}",
            )

        tensor = request.inputs[0]
        if tensor.name != INPUT_TEXT:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"неизвестный входной тензор '{tensor.name}', ожидается "
                f"'{INPUT_TEXT}' (см. ModelMetadata)",
            )
        if tensor.datatype != "BYTES":
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"тензор '{INPUT_TEXT}' должен иметь тип BYTES, получен '{tensor.datatype}'",
            )
        if len(tensor.shape) < 1:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"у тензора '{INPUT_TEXT}' не задана shape",
            )

        data = list(tensor.contents.bytes_contents)
        if not data:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"тензор '{INPUT_TEXT}' пуст: нужен хотя бы один текст",
            )
        if len(data) > self._settings.max_batch_size:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"размер батча {len(data)} превышает max_batch_size="
                f"{self._settings.max_batch_size}",
            )

        if any(int(dim) != 1 for dim in tensor.shape[1:]):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"тензор '{INPUT_TEXT}' должен иметь shape [-1, 1] или [batch, 1], "
                f"получена {list(tensor.shape)}",
            )
        if tensor.shape[0] >= 0 and tensor.shape[0] != len(data):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"shape[0]={tensor.shape[0]} не совпадает с числом элементов "
                f"в contents ({len(data)})",
            )

        texts = []
        for i, raw in enumerate(data):
            try:
                texts.append(raw.decode("utf-8"))
            except UnicodeDecodeError:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"inputs[0].contents.bytes_contents[{i}] не является валидным UTF-8",
                )
        return texts

    def _parse_requested_outputs(
        self, request: pb2.ModelInferRequest, context
    ) -> list[str]:
        if not request.outputs:
            return list(ALL_OUTPUTS)
        requested = []
        for output in request.outputs:
            if output.name not in ALL_OUTPUTS:
                context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    f"неизвестный выходной тензор '{output.name}'; доступны: "
                    f"{', '.join(ALL_OUTPUTS)}",
                )
            if output.name not in requested:
                requested.append(output.name)
        return requested


def build_server(
    model: SentimentModel,
    settings: Settings,
    feature_store: FeatureStore | None = None,
) -> tuple[grpc.Server, int]:
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=settings.grpc_workers),
        options=[
            ("grpc.max_receive_message_length", settings.grpc_max_message_bytes),
            ("grpc.max_send_message_length", settings.grpc_max_message_bytes),
            ("grpc.so_reuseport", 0),
        ],
    )
    pb2_grpc.add_GRPCInferenceServiceServicer_to_server(
        InferenceServicer(model, settings, feature_store), server
    )
    health_pb2_grpc.add_HealthServicer_to_server(
        OipHealthServicer(model, settings), server
    )

    try:
        from grpc_reflection.v1alpha import reflection

        oip_name = pb2.DESCRIPTOR.services_by_name["GRPCInferenceService"].full_name
        health_name = health_pb2.DESCRIPTOR.services_by_name["Health"].full_name
        reflection.enable_server_reflection(
            (oip_name, health_name, reflection.SERVICE_NAME), server
        )
    except ImportError:  # pragma: no cover
        LOGGER.warning("grpcio-reflection не установлен: reflection отключён")

    port = server.add_insecure_port(f"{settings.grpc_host}:{settings.grpc_port}")
    if port == 0 and settings.grpc_host == "[::]":
        port = server.add_insecure_port(f"0.0.0.0:{settings.grpc_port}")
    if port == 0:
        raise RuntimeError(
            f"не удалось слушать {settings.grpc_host}:{settings.grpc_port} (порт занят?)"
        )
    return server, port


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    settings = Settings.from_env()
    model = SentimentModel(settings)
    model.start_loading()

    server, port = build_server(model, settings)
    server.start()
    LOGGER.info(
        "gRPC Open Inference Protocol сервер слушает порт %d "
        "(модель '%s' <- %s, сервер '%s' v%s)",
        port,
        settings.model_name,
        settings.model_dir,
        settings.server_name,
        settings.server_version,
    )

    stop_event = threading.Event()

    def _handle_signal(signum, _frame) -> None:
        LOGGER.info("Получен сигнал %s, останавливаю сервер...", signal.Signals(signum).name)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    while not stop_event.is_set():
        stop_event.wait(timeout=3600)

    server.stop(grace=10).wait()
    LOGGER.info("Сервер остановлен")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
