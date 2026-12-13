from __future__ import annotations

import sys

import grpc

from .pb import pb2, pb2_grpc
from .settings import Settings


def main() -> int:
    port = Settings.from_env().grpc_port
    with grpc.insecure_channel(f"localhost:{port}") as channel:
        stub = pb2_grpc.GRPCInferenceServiceStub(channel)
        try:
            ready = stub.ServerReady(pb2.ServerReadyRequest(), timeout=5)
        except grpc.RpcError as exc:
            print(f"healthcheck: {exc.code().name}: {exc.details()}", file=sys.stderr)
            return 1
    print(f"ServerReady={ready.ready}")
    return 0 if ready.ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
