PY := .venv/bin/python
IMAGE := mlops-sentiment-grpc
# Единственный источник правды о версии — Settings.server_version (SERVER_VERSION)
TAG ?= $(shell $(PY) -c "from service.settings import Settings; print(Settings.server_version)" 2>/dev/null || echo 0.1.0)
MODEL_DIR := models/rubert-tiny-sentiment

.PHONY: protos export run client test docker-build docker-run

protos:
	$(PY) -m grpc_tools.protoc -I proto \
		--python_out=service/pb --grpc_python_out=service/pb \
		proto/open_inference_grpc.proto

export: $(MODEL_DIR)/model.onnx

$(MODEL_DIR)/model.onnx:
	$(PY) scripts/export_onnx.py

run: export
	$(PY) -m service.server

client:
	$(PY) -m service.client

test: export
	$(PY) -m pytest tests/ -v

docker-build: export
	docker build -t $(IMAGE):$(TAG) -t $(IMAGE):latest .

docker-run:
	docker run --rm -p 8081:8081 $(IMAGE):$(TAG)
