# ДЗ2: сервис ДЗ1 в Kubernetes

Развёртывание gRPC-инференса сентимента (KServe Open Inference Protocol,
[README проекта](../README.md)) в Kubernetes: Deployment с 2 репликами,
ClusterIP Service, ConfigMap, PVC + Job для модели, gRPC-пробы, HPA и
тестовая база признаков (все три дополнительных задания).

## Состав

| Файл | Что в нём |
|---|---|
| `configmap.yaml` | ConfigMap `inference-config`: `MODEL_NAME`, `MODEL_PATH` (п.3) |
| `secret.yaml` | Secret `inference-db`: креды базы признаков (п.8) |
| `pvc.yaml` | PVC `inference-data` под артефакты модели (п.4) |
| `job-model-download.yaml` | Job `model-download`: кладёт модель на том (п.4) |
| `deployment.yaml` | Deployment `inference`: 2 реплики, образ `:0.2.1`, requests/limits, readOnly-том, gRPC-пробы (п.1, 4, 5) |
| `service.yaml` | ClusterIP Service `inference`:8081 (п.2) |
| `hpa.yaml` | HPA `inference`: 2..3 реплики по CPU (п.7) |
| `feature-db.yaml` | PostgreSQL `feature-db` + сиды таблицы `features` (п.8) |
| `requests/` | примеры запросов: обычный инференс, инференс по признакам из БД, ServerMetadata |
| `check.yaml` | параметры для автопроверки |

## Запуск

```bash
kubectl apply -k k8s/
# эквивалент: kubectl apply -f k8s/configmap.yaml -f k8s/secret.yaml ... -f k8s/hpa.yaml
# (check.yaml — конфиг автопроверки, а не k8s-ресурс: kubectl apply -f k8s/
#  применит все ресурсы, но вернёт ошибку валидации на нём)

# Job кладёт модель на PVC, затем поды выходят на Ready
kubectl get job/model-download -w
kubectl get pods -l app=inference -w
```

Модель грузится с тома `inference-data` (смонтирован readOnly в `/data`),
`MODEL_PATH` и `MODEL_NAME` приходят из ConfigMap. Реплика становится Ready
только после загрузки модели (readinessProbe — exec `python -m
service.healthcheck`, внутри — RPC `ServerReady`; имя модели не участвует,
поэтому смена `MODEL_NAME` в ConfigMap не вешает rollout). livenessProbe —
native gRPC `grpc.health.v1.Health` по `service=''`, т.е. «процесс жив».

> PVC `ReadWriteOnce`: обе реплики должны оказаться на одном узле — на
> kind/minikube (1 узел) это всегда так. Для мультиузлового кластера нужен
> класс хранения с RWX/RWM (NFS, CephFS, ...).

## Пример inference-запроса (п.2)

Транспорт — gRPC, порт 8081. Пейлоад: [requests/infer.json](requests/infer.json).

Изнутри кластера (образ сервиса содержит демо-клиент):

```bash
kubectl run infer-demo --rm -i --restart=Never \
  --image=ghcr.io/lizzz33/mlops_hw:0.2.1 --image-pull-policy=IfNotPresent \
  -- python -m service.client --server inference:8081 \
     --text "Мне очень нравится!" --text "Всё плохо"
```

Снаружи через port-forward и grpcurl (reflection включён, proto-файлы не нужны;
BYTES в JSON — base64):

```bash
kubectl port-forward svc/inference 8081:8081
grpcurl -plaintext -d @ localhost:8081 inference.GRPCInferenceService/ModelInfer \
  < k8s/requests/infer.json
```

## Обновление и откат (п.6)

Образы `0.2.0` и `0.2.1` — release-коммиты, различающиеся версией в
метаданных: `inference.GRPCInferenceService/ServerMetadata` (запрос
[requests/server_metadata.json](requests/server_metadata.json)) возвращает
`version: "0.2.0"` и `"0.2.1"` соответственно. Деплой держит `0.2.1`.

> Взяты именно 0.2.x, а не 0.1.0 из ДЗ1: образы 0.1.x не обслуживают
> `grpc.health.v1`, на который опираются пробы из п.5, — обновление на 0.1.0
> «зависло» бы на NotReady подов. Пробы, требующиеся заданию, важнее
> историчности версии.

```bash
# обновление 0.2.0 -> 0.2.1 (деплой ниже стоит на 0.2.1; чтобы показать
# разницу, сначала откатитесь на 0.2.0 — или наоборот)
kubectl set image deployment/inference inference=ghcr.io/lizzz33/mlops_hw:0.2.1
kubectl rollout status deployment/inference
# метаданные: version=0.2.1
grpcurl -plaintext -d @ localhost:8081 inference.GRPCInferenceService/ServerMetadata \
  < k8s/requests/server_metadata.json   # после port-forward svc/inference

# откат к предыдущей ревизии
kubectl rollout undo deployment/inference
kubectl rollout status deployment/inference && \
  kubectl rollout history deployment/inference
```

`strategy.rollingUpdate` с `maxUnavailable: 0` — во время обновления обе
реплики не падают одновременно.

## HPA по CPU (п.7)

HPA `inference` держит 2..3 реплики, цель — 60% от `requests.cpu` (500m).
Нужен работающий metrics-server (в kind его нет из коробки):

```bash
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch -n kube-system deployment metrics-server --type=json \
  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
```

Нагрузочное демо (пода с 8 потоками, батч 32):

```bash
kubectl run loadgen --rm -i --restart=Never \
  --image=ghcr.io/lizzz33/mlops_hw:0.2.1 --image-pull-policy=IfNotPresent \
  -- python - <<'PY'
import threading, time
import grpc
from service.pb import pb2, pb2_grpc

def worker():
    with grpc.insecure_channel("inference:8081") as ch:
        stub = pb2_grpc.GRPCInferenceServiceStub(ch)
        req = pb2.ModelInferRequest(
            model_name="sentiment",
            inputs=[pb2.ModelInferRequest.InferInputTensor(
                name="TEXT", datatype="BYTES", shape=[32, 1],
                contents=pb2.InferTensorContents(
                    bytes_contents=["пример текста для нагрузки".encode()] * 32))])
        end = time.time() + 600
        while time.time() < end:
            stub.ModelInfer(req, timeout=30)

threads = [threading.Thread(target=worker, daemon=True) for _ in range(8)]
[t.start() for t in threads]
time.sleep(600)
PY

kubectl get hpa inference -w   # 2 -> 3 при росте CPU, обратно после снятия нагрузки
```

## База признаков (п.8)

PostgreSQL (`feature-db`) с таблицей `features(id, text)`; креды сервис
получает из Secret `inference-db`. Во входном тензоре `TEXT` строка
`@<id>` — это ссылка на признак: сервер подставляет текст из базы, поэтому
результат инференса зависит от её содержимого:

```bash
grpcurl -plaintext -d @ localhost:8081 inference.GRPCInferenceService/ModelInfer \
  < k8s/requests/infer_feature.json
# PREDICTED_LABEL: positive (review-1), negative (review-2)
```

Поменяли признак в базе — изменился ответ на тот же запрос:

```bash
kubectl exec deploy/feature-db -- psql -U sentiment -d features -c \
  "UPDATE features SET text = 'Всё ужасно, больше ни за что.' WHERE id = 'review-1';"
# повторный запрос с @review-1 -> negative
```

Ошибки: неизвестный `@id` → `NOT_FOUND`, база недоступна → `UNAVAILABLE`,
`@id` при ненастроенной базе → `INVALID_ARGUMENT`. Наличие базы видно в
`ModelMetadata.properties["feature_store"]`.

## Секреты

Secret `inference-db` в манифесте с `stringData` — тестовые креды ради
воспроизводимой проверки. В реальном окружении — sealed-secrets /
external-secrets или создание Secрета вручную:

```bash
kubectl create secret generic inference-db \
  --from-literal=DB_HOST=feature-db --from-literal=DB_PORT=5432 \
  --from-literal=DB_NAME=features --from-literal=DB_USER=sentiment \
  --from-literal=DB_PASSWORD='<настоящий пароль>'
```
