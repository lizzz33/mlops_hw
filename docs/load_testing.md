# Нагрузочное тестирование gRPC-сервера

**Дата:** 2026-12-10
**Объект:** gRPC-сервис `inference.GRPCInferenceService` (порт 8081, инференс на CPU)
**Инструмент:** [ghz](https://github.com/bojand/ghz) — CLI-нагрузчик для gRPC.

## Цель

Найти пределы сервиса и его поведение у предела:

* **потолок RPS** — нагрузка, после которой латентность p99 перестаёт укладываться;
* **латентность vs concurrency** — как быстро копится очередь запросов;
* **эффект батча** — выигрыш от одного запроса с `shape [N,1]` вместо N одиночных;
* **устойчивость** — живучесть health-чеков под нагрузкой, отсутствие ошибок/утечек.

Ожидание из архитектуры: инференс сериализован (`_infer_lock`
в [service/sentiment_model.py](../service/sentiment_model.py)), поэтому потолок RPS ≈
`1000 / латентность_инференса`, а рост concurrency сверх этого в основном
растягивает p99, не добавляя RPS. Проверяем это.

## Подготовка

1. Установить ghz (бинарник с GitHub Releases или `go install github.com/bojand/ghz/cmd/ghz@latest`).
2. Поднять сервер в Docker с фиксированным CPU и логом в файл:

   ```bash
   docker run --rm -p 8081:8081 --cpus=4 --name load mlops-sentiment-grpc:0.1.0 \
     2>&1 | tee server.log
   ```

3. Дождаться модели (модель запечена в образ и грузится секунды, но без
   ожидания валидные запросы получают `UNAVAILABLE` и портят статистику):

   ```bash
   grpcurl -plaintext -d '{}' localhost:8081 inference.GRPCInferenceService/ServerReady
   # ready: true
   # или без grpcurl:
   .venv/bin/python -m service.client --server localhost:8081
   ```

## Прогоны

Скелет общий, меняются только флаги сценария (таблица ниже):

```bash
ghz --insecure --proto proto/open_inference_grpc.proto \
  --call inference.GRPCInferenceService/ModelInfer \
  -d '{"model_name":"sentiment","inputs":[{"name":"TEXT","datatype":"BYTES","shape":[1,1],
      "contents":{"bytes_contents":["0JzQvdC1INC+0YfQtdC90Ywg0L3RgNCw0LLQuNGC0YHRjyE="]}}]}' \
  --connections 8 --cpus 2 -O html -o loadtest/report.html localhost:8081 <ФЛАГИ СЦЕНАРИЯ>
```

Пейлоады лежат готовые в `loadtest/`: `payload_a.json`, `payload_b.json`
(одиночные тексты, для чередования между прогонами) и `batch.json` (батч из
5 строк); файловый пейлоад — `-D loadtest/payload_a.json` вместо `-d`.

`BYTES` в JSON — base64: `printf '%s' 'текст' | base64`.

| # | Сценарий | Флаги сценария | Что смотрим |
|---|---|---|---|
| 1 | Бейзлайн | `-c 1 -n 50 --connections 1` | латентность одиночного `ModelInfer` |
| 2 | Потолок RPS | `--load-schedule=step --load-start=5 --load-step=10 --load-end=200 --load-step-duration=30s -z 12m` | RPS, после которой p99 резко растёт |
| 3 | Concurrency-лестница | `--concurrency-schedule=step --concurrency-start=1 --concurrency-end=32 --concurrency-step=4 --concurrency-step-duration=30s -z 10m` | p99 при росте очереди |
| 4 | Батч вместо одиночных | `-c 8 -n 200 -D loadtest/batch.json` | RPS **на текст**, а не на запрос |

`batch.json` — батч из 5 строк (`shape[0]` = числу строк, лимит
`MAX_BATCH_SIZE=32`).

5. **Health-чеки под нагрузкой.** В одном терминале запустить нагрузку
(сценарий 2), в другом — имитировать K8s-пробу:

   ```bash
   ghz --insecure --proto proto/open_inference_grpc.proto \
     --call inference.GRPCInferenceService/ServerLive \
     -d '{}' -c 1 -n 300 --rps 10 --connections 1 localhost:8081
   ```

   `ServerLive` не трогает модель; если его p99 растёт вместе с нагрузкой —
   все воркеры заняты инференсом, и оркестратор начнёт рестартовать под.

## Метрики во время прогона

| Источник | Что берём |
|---|---|
| ghz (summary / html) | RPS, p50/p90/p99/max, доля ошибок |
| `server.log` | серверская латентность: `ModelInfer: batch=N, X.X ms` |
| `docker stats load` | CPU и RSS контейнера |

Серверные перцентили из лога (разница с клиентскими = очередь gRPC):

```bash
grep ModelInfer server.log | grep -oP '[0-9.]+(?= ms)' \
  | sort -n | awk '{a[NR]=$1} END {printf "p50=%.1f p99=%.1f\n", a[int(NR*0.5)], a[int(NR*0.99)]}'
```

## Отчёт

Таблица «сценарий → RPS, p50/p95/p99, % ошибок» плюс выводы: точка насыщения,
целевой SLA (например, «p99 < 300 мс при 30 RPS»), влияние батча.

## Подводные камни

* **Нагрузчик и сервер на одной машине (WSL2).** ghz по умолчанию берёт все
  ядра (`--cpus=12`) — обязательно ограничивайте (`--cpus 2`), иначе меряете
  друг друга. Абсолютные цифры на такой связке относительные: сравнивайте
  прогоны между собой, не с «промышленными» значениями.
* **Один коннект по умолчанию** (`--connections 1`) — все виртуальные
  пользователи на одном HTTP/2-соединении; для реализма ставьте 4–8.
* **Одинаковые фразы** — одинаковая длина после токенизации, латентность
  занижается; между прогонами меняйте набор строк.
* **Строчный лог ModelInfer** ([service/server.py](../service/server.py))
  добавляет оверхед на высокой нагрузке, но это единственный источник
  серверской латентности — не отключайте, просто учитывайте.
* Всегда ждать `ServerReady=true` перед прогоном.