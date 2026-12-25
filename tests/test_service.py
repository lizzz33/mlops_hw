from __future__ import annotations

import time

import grpc
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc

from service.feature_store import FeatureStoreError
from service.pb import pb2, pb2_grpc
from service.sentiment_model import SentimentModel
from service.server import (
    INPUT_TEXT,
    OUTPUT_LABEL,
    OUTPUT_PROBABILITIES,
    build_server,
)
from service.settings import Settings

SETTINGS = Settings(grpc_port=0, grpc_workers=2, max_batch_size=4)
MODEL_LOAD_TIMEOUT_S = 60


def _wait_model_ready(stub) -> None:
    deadline = time.monotonic() + MODEL_LOAD_TIMEOUT_S
    while time.monotonic() < deadline:
        if stub.ServerReady(pb2.ServerReadyRequest(), timeout=10).ready:
            return
        time.sleep(1)
    pytest.fail(f"модель не загрузилась за {MODEL_LOAD_TIMEOUT_S} с")


@pytest.fixture(scope="module")
def model():
    model = SentimentModel(SETTINGS)
    model.start_loading()
    return model


@pytest.fixture(scope="module")
def stub(model):
    server, port = build_server(model, SETTINGS)
    server.start()
    try:
        with grpc.insecure_channel(f"localhost:{port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=10)
            s = pb2_grpc.GRPCInferenceServiceStub(channel)
            _wait_model_ready(s)
            yield s
    finally:
        server.stop(None).wait()


def make_request(texts: list[str], **overrides) -> pb2.ModelInferRequest:
    tensor = pb2.ModelInferRequest.InferInputTensor(
        name=INPUT_TEXT,
        datatype="BYTES",
        shape=[len(texts), 1],
        contents=pb2.InferTensorContents(
            bytes_contents=[t.encode("utf-8") for t in texts]
        ),
    )
    request = pb2.ModelInferRequest(model_name=SETTINGS.model_name, inputs=[tensor])
    for field, value in overrides.items():
        setattr(request, field, value)
    return request


def test_server_live(stub):
    assert stub.ServerLive(pb2.ServerLiveRequest()).live is True


def test_server_ready(stub):
    assert stub.ServerReady(pb2.ServerReadyRequest()).ready is True


def test_model_ready_known_and_unknown(stub):
    known = stub.ModelReady(pb2.ModelReadyRequest(name=SETTINGS.model_name))
    assert known.ready is True
    unknown = stub.ModelReady(pb2.ModelReadyRequest(name="no-such-model"))
    assert unknown.ready is False


def test_server_metadata(stub):
    meta = stub.ServerMetadata(pb2.ServerMetadataRequest())
    assert meta.name == SETTINGS.server_name
    assert meta.version == SETTINGS.server_version


def test_model_metadata_contract(stub):
    meta = stub.ModelMetadata(pb2.ModelMetadataRequest(name=SETTINGS.model_name))
    assert meta.name == SETTINGS.model_name
    assert list(meta.versions) == [SETTINGS.model_version]

    (only_input,) = meta.inputs
    assert only_input.name == INPUT_TEXT
    assert only_input.datatype == "BYTES"
    assert list(only_input.shape) == [-1, 1]

    outputs = {t.name: t for t in meta.outputs}
    assert outputs[OUTPUT_LABEL].datatype == "BYTES"
    assert list(outputs[OUTPUT_LABEL].shape) == [-1, 1]
    assert outputs[OUTPUT_PROBABILITIES].datatype == "FP32"
    assert outputs[OUTPUT_PROBABILITIES].shape[0] == -1
    assert outputs[OUTPUT_PROBABILITIES].shape[1] == 3

    assert meta.properties["labels"].split(",") == ["negative", "neutral", "positive"]


def test_model_metadata_unknown_model(stub):
    with pytest.raises(grpc.RpcError) as exc_info:
        stub.ModelMetadata(pb2.ModelMetadataRequest(name="no-such-model"))
    assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND


def test_infer_labels(stub):
    response = stub.ModelInfer(
        make_request(["Это прекрасно, я в восторге!", "Ужасно, всё сломалось, я в ярости"])
    )
    outputs = {o.name: o for o in response.outputs}
    labels = [b.decode("utf-8") for b in outputs[OUTPUT_LABEL].contents.bytes_contents]
    assert labels == ["positive", "negative"]

    probs = list(outputs[OUTPUT_PROBABILITIES].contents.fp32_contents)
    assert max(probs[:3]) == probs[2]
    assert max(probs[3:]) == probs[3]


def test_infer_batch_and_shapes(stub):
    texts = ["Спасибо, всё работает!", "Документ подписан и отправлен.", "Отвратительный сервис"]
    response = stub.ModelInfer(make_request(texts))
    outputs = {o.name: o for o in response.outputs}
    assert list(outputs[OUTPUT_LABEL].shape) == [3, 1]
    assert len(outputs[OUTPUT_LABEL].contents.bytes_contents) == 3
    assert list(outputs[OUTPUT_PROBABILITIES].shape) == [3, 3]
    assert len(outputs[OUTPUT_PROBABILITIES].contents.fp32_contents) == 9
    flat = list(outputs[OUTPUT_PROBABILITIES].contents.fp32_contents)
    for i in range(3):
        assert abs(sum(flat[i * 3 : i * 3 + 3]) - 1.0) < 1e-4


def test_infer_id_passthrough(stub):
    response = stub.ModelInfer(make_request(["привет"], id="my-request-id-42"))
    assert response.id == "my-request-id-42"


def test_infer_requested_output_filtering(stub):
    request = make_request(["отлично"])
    request.outputs.add(name=OUTPUT_LABEL)
    response = stub.ModelInfer(request)
    assert [o.name for o in response.outputs] == [OUTPUT_LABEL]


def _assert_invalid_argument(stub, request):
    with pytest.raises(grpc.RpcError) as exc_info:
        stub.ModelInfer(request)
    assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    return exc_info.value


def test_infer_unknown_model(stub):
    with pytest.raises(grpc.RpcError) as exc_info:
        stub.ModelInfer(make_request(["текст"], model_name="no-such-model"))
    assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND


def test_infer_wrong_tensor_name(stub):
    tensor = pb2.ModelInferRequest.InferInputTensor(
        name="WRONG",
        datatype="BYTES",
        shape=[1, 1],
        contents=pb2.InferTensorContents(bytes_contents=[b"text"]),
    )
    request = pb2.ModelInferRequest(model_name=SETTINGS.model_name, inputs=[tensor])
    _assert_invalid_argument(stub, request)


def test_infer_wrong_datatype(stub):
    tensor = pb2.ModelInferRequest.InferInputTensor(
        name=INPUT_TEXT,
        datatype="FP32",
        shape=[1, 1],
        contents=pb2.InferTensorContents(fp32_contents=[0.5]),
    )
    request = pb2.ModelInferRequest(model_name=SETTINGS.model_name, inputs=[tensor])
    _assert_invalid_argument(stub, request)


def test_infer_batch_too_large(stub):
    texts = ["текст"] * (SETTINGS.max_batch_size + 1)
    _assert_invalid_argument(stub, make_request(texts))


def test_infer_shape_mismatch(stub):
    tensor = pb2.ModelInferRequest.InferInputTensor(
        name=INPUT_TEXT,
        datatype="BYTES",
        shape=[5, 1],
        contents=pb2.InferTensorContents(bytes_contents=[b"\xd0\xb0", b"\xd0\xb1"]),
    )
    request = pb2.ModelInferRequest(model_name=SETTINGS.model_name, inputs=[tensor])
    _assert_invalid_argument(stub, request)


def test_infer_rejects_raw_contents(stub):
    request = pb2.ModelInferRequest(
        model_name=SETTINGS.model_name,
        inputs=[
            pb2.ModelInferRequest.InferInputTensor(
                name=INPUT_TEXT, datatype="BYTES", shape=[1, 1]
            )
        ],
        raw_input_contents=[b"\x05text!"],
    )
    _assert_invalid_argument(stub, request)


def test_infer_invalid_utf8(stub):
    tensor = pb2.ModelInferRequest.InferInputTensor(
        name=INPUT_TEXT,
        datatype="BYTES",
        shape=[1, 1],
        contents=pb2.InferTensorContents(bytes_contents=[b"\xff\xfe\x00"]),
    )
    request = pb2.ModelInferRequest(model_name=SETTINGS.model_name, inputs=[tensor])
    _assert_invalid_argument(stub, request)


def test_infer_unknown_requested_output(stub):
    request = make_request(["текст"])
    request.outputs.add(name="NO_SUCH_OUTPUT")
    _assert_invalid_argument(stub, request)


# --- grpc.health.v1 (пробы Kubernetes) ---


@pytest.fixture(scope="module")
def health_stub(model):
    server, port = build_server(model, SETTINGS)
    server.start()
    try:
        with grpc.insecure_channel(f"localhost:{port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=10)
            yield health_pb2_grpc.HealthStub(channel)
    finally:
        server.stop(None).wait()


def test_health_process_serving(health_stub):
    response = health_stub.Check(health_pb2.HealthCheckRequest(), timeout=10)
    assert response.status == health_pb2.HealthCheckResponse.SERVING


def test_health_model_serving(health_stub):
    request = health_pb2.HealthCheckRequest(service=SETTINGS.model_name)
    assert health_stub.Check(request, timeout=10).status == health_pb2.HealthCheckResponse.SERVING


def test_health_model_not_serving_until_loaded():
    model = SentimentModel(SETTINGS)  # start_loading() не вызываем
    server, port = build_server(model, SETTINGS)
    server.start()
    try:
        with grpc.insecure_channel(f"localhost:{port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=10)
            stub = health_pb2_grpc.HealthStub(channel)
            request = health_pb2.HealthCheckRequest(service=SETTINGS.model_name)
            response = stub.Check(request, timeout=10)
    finally:
        server.stop(None).wait()
    assert response.status == health_pb2.HealthCheckResponse.NOT_SERVING


def test_health_any_name_tracks_model_readiness(health_stub):
    # непустое имя — не привязано к MODEL_NAME (смена имени модели не роняет Ready)
    request = health_pb2.HealthCheckRequest(service="no-such-service")
    assert health_stub.Check(request, timeout=10).status == health_pb2.HealthCheckResponse.SERVING
    request = health_pb2.HealthCheckRequest(service="model")
    assert health_stub.Check(request, timeout=10).status == health_pb2.HealthCheckResponse.SERVING


# --- база признаков (ДЗ2, доп. задание) ---

FAKE_FEATURES = {
    "review-1": "Превосходный сервис, всё работает быстро и чётко!",
    "review-2": "Отвратительно: всё сломалось, поддержка молчит.",
}


class FakeStore:
    def __init__(self, table: dict[str, str]) -> None:
        self._table = dict(table)

    def resolve(self, feature_ids):
        return {i: self._table[i] for i in feature_ids if i in self._table}


class BrokenStore:
    def resolve(self, feature_ids):
        raise FeatureStoreError("СУБД недоступна")


@pytest.fixture(scope="module")
def fs_stub(model):
    server, port = build_server(model, SETTINGS, feature_store=FakeStore(FAKE_FEATURES))
    server.start()
    try:
        with grpc.insecure_channel(f"localhost:{port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=10)
            yield pb2_grpc.GRPCInferenceServiceStub(channel)
    finally:
        server.stop(None).wait()


def test_infer_feature_refs(fs_stub):
    response = fs_stub.ModelInfer(
        make_request(["@review-1", "@review-2"])
    )
    outputs = {o.name: o for o in response.outputs}
    labels = [b.decode("utf-8") for b in outputs[OUTPUT_LABEL].contents.bytes_contents]
    assert labels == ["positive", "negative"]


def test_infer_feature_refs_mixed_with_texts(fs_stub):
    response = fs_stub.ModelInfer(
        make_request(["@review-1", "Просто обычный текст без ссылки", "@review-2"])
    )
    outputs = {o.name: o for o in response.outputs}
    labels = [b.decode("utf-8") for b in outputs[OUTPUT_LABEL].contents.bytes_contents]
    assert labels[0] == "positive"
    assert labels[2] == "negative"


def test_infer_feature_ref_not_found(fs_stub):
    with pytest.raises(grpc.RpcError) as exc_info:
        fs_stub.ModelInfer(make_request(["@no-such-feature"]))
    assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND


def test_infer_feature_ref_without_store(stub):
    _assert_invalid_argument(stub, make_request(["@review-1"]))


def test_infer_feature_store_error(model):
    server, port = build_server(model, SETTINGS, feature_store=BrokenStore())
    server.start()
    try:
        with grpc.insecure_channel(f"localhost:{port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=10)
            s = pb2_grpc.GRPCInferenceServiceStub(channel)
            with pytest.raises(grpc.RpcError) as exc_info:
                s.ModelInfer(make_request(["@review-1"]), timeout=10)
    finally:
        server.stop(None).wait()
    assert exc_info.value.code() == grpc.StatusCode.UNAVAILABLE


def test_model_metadata_mentions_feature_store(fs_stub):
    meta = fs_stub.ModelMetadata(
        pb2.ModelMetadataRequest(name=SETTINGS.model_name), timeout=10
    )
    assert "feature_store" in meta.properties
