# Инференс-сервис сентимента русского текста (Open Inference Protocol, gRPC)

Простой веб-сервис, реализующий контракт
[KServe Open Inference Protocol](https://github.com/kserve/open-inference-protocol)
v1 поверх gRPC, для модели сентимента
[`cointegrated/rubert-tiny-sentiment-balanced`](https://huggingface.co/cointegrated/rubert-tiny-sentiment-balanced)
(обоснование выбора модели — [docs/model_choice.md](docs/model_choice.md)).

Модель (тексты на русском) → метка класса `negative` / `neutral` / `positive`
и вероятности всех классов. Инференс на CPU, латентность — единицы–десятки мс
на батч.

Инференс-стек: **onnxruntime + tokenizers** — без torch и transformers в
рентайме. Модель экспортирована в ONNX и запечена в docker-образ вместе с
токенизатором: при старте контейнера ничего не скачивается, образ
~0.5 ГБ несжатый.

## Структура проекта

```
proto/open_inference_grpc.proto   официальный proto-контракт KServe OIP (v1)
Dockerfile                        multi-stage-образ (python:3.12-slim, onnxruntime)
scripts/export_onnx.py            экспорт модели HF -> ONNX (локально/CI, make export)
models/rubert-tiny-sentiment/     артефакты экспорта: model.onnx, tokenizer.json, labels.json
docs/                             model_choice.md, методика и отчёт нагрузочного тестирования
loadtest/                         пейлоады ghz + парсер отчётов
k8s/                              манифесты ДЗ2 + check.yaml + примеры запросов (см. k8s/README.md)
service/
  settings.py                     конфигурация из переменных окружения
  sentiment_model.py              обёртка модели: фоновая загрузка + predict()
  feature_store.py                база признаков PostgreSQL (ДЗ2, опционально)
  server.py                       gRPC-сервер: все RPC контракта + валидация
  client.py                       демо-клиент
  healthcheck.py                  проба для Docker/K8s (ServerReady)
  pb/                             СГЕНЕРИРОВАННЫЕ стабы (make protos)
tests/                            интеграционные тесты (реальный gRPC-сервер)
```

## Контракт

gRPC-сервис `inference.GRPCInferenceService` (порт по умолчанию **8081**),
все RPC из спецификации:

| RPC | Назначение |
|---|---|
| `ServerLive` | процесс жив и отвечает |
| `ServerReady` | сервер готов к инференсу (модель загружена) |
| `ModelReady` | готовность конкретной модели |
| `ServerMetadata` | имя/версия сервера |
| `ModelMetadata` | входы/выходы модели, типы и shape |
| `ModelInfer` | инференс |

Модель загружается в фоновом потоке: сразу после старта `ServerLive=true`,
а `ServerReady`/`ModelReady` становятся `true` после загрузки весов.

### Тензоры ModelInfer

Токенизация выполняется **на сервере** — клиент присылает готовые строки.

| Тензор | Тип | Shape | Содержимое |
|---|---|---|---|
| вход `TEXT` | `BYTES` | `[-1, 1]` | батч строк UTF-8, по одной на элемент |
| выход `PREDICTED_LABEL` | `BYTES` | `[-1, 1]` | метка для каждой строки |
| выход `PROBABILITIES` | `FP32` | `[-1, 3]` | вероятности классов в порядке `negative, neutral, positive` |

Данные передаются через `InferTensorContents` (`bytes_contents` /
`fp32_contents`). `raw_input_contents`/`raw_output_contents` не
поддерживаются и отклоняются с `INVALID_ARGUMENT`. Если в запросе указан
`outputs[]`, сервер вернёт только запрошенные тензоры.

Ошибки контракта: неизвестная модель → `NOT_FOUND`; модель ещё грузится →
`UNAVAILABLE`; неверное имя/тип/shape тензора, невалидный UTF-8, превышение
`max_batch_size` → `INVALID_ARGUMENT`.

## Установка

```bash
python3 -m venv .venv
# torch строго CPU-сборкой, иначе pip притащит CUDA-версию на ~2.5 ГБ
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements-export.txt   # инструментарий экспорта в ONNX
.venv/bin/pip install -r requirements-dev.txt
make protos   # сгенерировать gRPC-стабы из proto/
make export   # экспортировать модель в ONNX: models/rubert-tiny-sentiment/
```

Экспорт скачивает исходную модель с HuggingFace (~45 МБ) в локальный кэш и
сверяет прогнозы torch vs onnxruntime (расхождение ~1e-7). Артефакты в
`models/` в git не хранятся — генерируются `make export`; тесты и сборка
образа запускают его сами, если их нет.

## Запуск

```bash
.venv/bin/python -m service.server     # или: make run
```

### Docker

```bash
make docker-build    # или: docker build -t mlops-sentiment-grpc:0.1.0 .
make docker-run      # или: docker run --rm -p 8081:8081 mlops-sentiment-grpc:0.1.0
```

Multi-stage-образ на `python:3.12-slim`: зависимости (onnxruntime + tokenizers
+ grpc-стек, полный список с пинами — requirements.txt) ставятся в venv на
стенде и копируются в рантайм; контейнер работает от непривилегированного
пользователя `svc`, останавливается по SIGTERM с grace 10 с.

Модель в ONNX (~45 МБ) и токенизатор **запечены в образ**: при старте ничего
не скачивается из сети, готовность через секунды. Итоговый размер — ~0.5 ГБ
несжатый / ~0.15 ГБ в registry.

Healthcheck (`docker ps` показывает health) — `python -m service.healthcheck`:
healthy, когда модель загрузилась (`ServerReady`).
Конфигурация (порт, лимиты и т.д.) переопределяется переменными
окружения `docker run -e` (см. таблицу ниже).

## Проверка

Демо-клиент (health-чеки → метаданные → инференс трёх фраз):

```bash
.venv/bin/python -m service.client
# или точечно:
.venv/bin/python -m service.client --text "Мне очень нравится!" --text "Всё плохо"
```

grpcurl (reflection включён, proto-файлы не нужны; BYTES в JSON — base64):

```bash
grpcurl -plaintext localhost:8081 list
grpcurl -plaintext -d '{}' localhost:8081 inference.GRPCInferenceService/ServerReady
grpcurl -plaintext -d '{"name": "sentiment"}' \
  localhost:8081 inference.GRPCInferenceService/ModelMetadata
grpcurl -plaintext -d @ localhost:8081 inference.GRPCInferenceService/ModelInfer <<'EOF'
{
  "model_name": "sentiment",
  "inputs": [{
    "name": "TEXT",
    "datatype": "BYTES",
    "shape": [1, 1],
    "contents": { "bytes_contents": ["0JLRgdC10Lwg0L/QvtC70LQh"] }
  }]
}
EOF
```

Тесты (поднимают сервер в том же процессе, модель грузится из `models/`):

```bash
make test
```

## Конфигурация (переменные окружения)

| Переменная | По умолчанию | Описание |
|---|---|---|
| `MODEL_PATH` | `models/rubert-tiny-sentiment` | каталог артефактов ONNX (ДЗ2; приоритетнее `MODEL_DIR`) |
| `MODEL_DIR` | `models/rubert-tiny-sentiment` | то же, имя из ДЗ1 (используется, если `MODEL_PATH` не задан) |
| `MODEL_NAME` | `sentiment` | имя модели в контракте OIP |
| `MODEL_VERSION` | `1` | версия модели |
| `GRPC_HOST` | `[::]` | адрес прослушивания |
| `GRPC_PORT` | `8081` | порт gRPC (0 — ephemeral, для тестов) |
| `GRPC_WORKERS` | `8` | потоков в thread pool сервера |
| `GRPC_MAX_MESSAGE_BYTES` | `4194304` | лимит размера сообщения |
| `MAX_BATCH_SIZE` | `32` | максимум текстов в одном запросе |
| `MAX_TEXT_LENGTH` | `512` | максимум токенов (транкация) |
| `SERVER_NAME` | `mlops-sentiment-grpc` | имя в `ServerMetadata` |
| `SERVER_VERSION` | `0.2.1` | версия в `ServerMetadata` |
| `DB_HOST` | — | база признаков PostgreSQL (ДЗ2): пусто — базы нет, `@<id>` отклоняется |
| `DB_PORT` | `5432` | порт базы признаков |
| `DB_NAME` | — | имя базы |
| `DB_USER` | — | пользователь базы |
| `DB_PASSWORD` | — | пароль базы |

## CI/CD: сборка и поставка

Пайплайн в GitHub Actions —
[.github/workflows/docker.yml](.github/workflows/docker.yml):
**экспорт модели в ONNX → тесты → сборка образа → smoke-тест (поднимаем
контейнер, гоняем демо-клиент) → push в GitHub Container Registry**.
Артефакты экспорта передаются из джобы тестов в сборку как artifact.

Образ: `ghcr.io/lizzz33/mlops_hw`. Настраивать ничего не нужно — push идёт под
встроенным `GITHUB_TOKEN` (`packages: write`). Важно: при первой публикации
пакет GHCR получается **private** даже у публичного репозитория — после
первого пуша откройте страницу пакета и переключите видимость на Public
(Package settings → Danger Zone → Change visibility), иначе проверить образ
извне будет нельзя.

Триггеры: push в `main`, теги `v*.*.*` (тег `v1.2.3` → образы `1.2.3`, `1.2`,
`sha-<commit>`, `latest`), ручной запуск. В PR образ собирается и прогоняется
smoke-тест, но не пушится.

Проверка опубликованного образа:

```bash
docker run --rm -p 8081:8081 ghcr.io/lizzz33/mlops_hw:latest
.venv/bin/python -m service.client    # в другом терминале
```

## Нагрузочное тестирование

Методика — [docs/load_testing.md](docs/load_testing.md), итоги последнего
прогона — [docs/load_testing_report.md](docs/load_testing_report.md):
потолок RPS и p99 одиночного инстанса, эффект батча, поведение health-чеков
под насыщением.

## ДЗ2: Kubernetes

Манифесты и инструкция по развёртыванию/проверке — [k8s/README.md](k8s/README.md),
параметры автопроверки — [k8s/check.yaml](k8s/check.yaml). Коротко:

- **Deployment `inference`**: 2 реплики, образ зафиксирован тегом
  (`ghcr.io/lizzz33/mlops_hw:0.2.1`), requests/limits CPU+RAM;
- **ClusterIP Service `inference:8081`** (gRPC, пример запроса —
  [k8s/requests/infer.json](k8s/requests/infer.json));
- **ConfigMap `inference-config`**: `MODEL_NAME`/`MODEL_PATH`;
- **PVC `inference-data`** + **Job `model-download`**: модель кладётся Job-ом
  на том и монтируется в обе реплики readOnly;
- **Пробы**: readinessProbe — gRPC `grpc.health.v1.Health` по сервису
  `sentiment` (Ready только после загрузки модели), livenessProbe — по
  `service=''` (процесс жив);
- доп. задания: **обновление/откат** (образы 0.2.0/0.2.1, различаются
  версией в `ServerMetadata`), **HPA** 2..3 реплики по CPU, **база
  признаков** PostgreSQL — креды в Secret `inference-db`, запрос со ссылкой
  `@<id>` в тензоре TEXT разрешается текстом из базы.

Изменения в самом сервисе (вошли в 0.2.x): переменная `MODEL_PATH` (алиас
`MODEL_DIR`), стандартный health-сервис `grpc.health.v1` для родных
gRPC-проб Kubernetes, опциональная база признаков (`@<id>` → текст из
PostgreSQL, креды через `DB_*`).

## Дальнейшие шаги

REST-вариант протокола, метрики/мониторинг — по плану ДЗ
(см. [docs/model_choice.md](docs/model_choice.md)).
