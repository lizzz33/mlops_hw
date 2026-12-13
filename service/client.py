from __future__ import annotations

import argparse
import logging
import sys
import uuid

import grpc

from .pb import pb2, pb2_grpc
from .server import INPUT_TEXT, OUTPUT_LABEL, OUTPUT_PROBABILITIES

DEFAULT_SERVER = "localhost:8081"
DEFAULT_MODEL = "sentiment"
SAMPLE_TEXTS = [
    "Этот сервис просто великолепен, большое спасибо!",
    "Поезд прибывает на второй путь, стоянка две минуты.",
    "Ужасное качество, зря потратил деньги.",
]


def build_infer_request(model_name: str, texts: list[str]) -> pb2.ModelInferRequest:
    return pb2.ModelInferRequest(
        model_name=model_name,
        id=f"client-{uuid.uuid4().hex[:8]}",
        inputs=[
            pb2.ModelInferRequest.InferInputTensor(
                name=INPUT_TEXT,
                datatype="BYTES",
                shape=[len(texts), 1],
                contents=pb2.InferTensorContents(
                    bytes_contents=[text.encode("utf-8") for text in texts]
                ),
            )
        ],
    )


def print_infer_response(response: pb2.ModelInferResponse, labels_order: list[str]) -> None:
    labels: list[str] = []
    probabilities: list[list[float]] = []
    for output in response.outputs:
        if output.name == OUTPUT_LABEL:
            labels = [b.decode("utf-8") for b in output.contents.bytes_contents]
        elif output.name == OUTPUT_PROBABILITIES:
            width = output.shape[1]
            flat = list(output.contents.fp32_contents)
            probabilities = [flat[i : i + width] for i in range(0, len(flat), width)]

    for i in range(max(len(labels), len(probabilities))):
        label = labels[i] if i < len(labels) else "?"
        row = probabilities[i] if i < len(probabilities) else []
        pairs = ", ".join(
            f"{name}={row[j]:.3f}"
            for j, name in enumerate(labels_order)
            if j < len(row)
        )
        print(f"  [{i}] {label:9s} {pairs}".rstrip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OIP gRPC клиент-демо")
    parser.add_argument("--server", default=DEFAULT_SERVER, help="host:port")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="имя модели")
    parser.add_argument(
        "--text", action="append", help="текст для инференса (можно повторять)"
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="таймаут RPC, сек")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.ERROR)
    with grpc.insecure_channel(args.server) as channel:
        stub = pb2_grpc.GRPCInferenceServiceStub(channel)
        try:
            live = stub.ServerLive(pb2.ServerLiveRequest(), timeout=args.timeout)
            ready = stub.ServerReady(pb2.ServerReadyRequest(), timeout=args.timeout)
            print(f"ServerLive={live.live}  ServerReady={ready.ready}  ({args.server})")
            if not live.live:
                return 1
            if not ready.ready:
                print("Модель ещё загружается, повторите позже")
                return 1

            model_ready = stub.ModelReady(
                pb2.ModelReadyRequest(name=args.model), timeout=args.timeout
            )
            print(f"ModelReady('{args.model}')={model_ready.ready}")
            if not model_ready.ready:
                return 1

            metadata = stub.ModelMetadata(
                pb2.ModelMetadataRequest(name=args.model), timeout=args.timeout
            )
            labels_order = (
                metadata.properties.get("labels", "").split(",") if metadata.properties else []
            )
            print(
                f"ModelMetadata: name={metadata.name} version={metadata.versions} "
                f"platform={metadata.platform}"
            )
            for tensor in metadata.inputs:
                print(f"  input  {tensor.name}: {tensor.datatype} {list(tensor.shape)}")
            for tensor in metadata.outputs:
                print(f"  output {tensor.name}: {tensor.datatype} {list(tensor.shape)}")

            texts = args.text if args.text else SAMPLE_TEXTS
            print(f"ModelInfer: batch={len(texts)}")
            response = stub.ModelInfer(build_infer_request(args.model, texts), timeout=args.timeout)
            print(f"  id={response.id}")
            print_infer_response(response, labels_order)
            return 0
        except grpc.RpcError as exc:
            print(f"RPC {exc.code().name}: {exc.details()}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
