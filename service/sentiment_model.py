from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .settings import Settings

LOGGER = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    pass


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


class SentimentModel:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._tokenizer: Tokenizer | None = None
        self._session: ort.InferenceSession | None = None
        self._labels: list[str] = []
        self._load_error: BaseException | None = None
        self._load_thread: threading.Thread | None = None

    def start_loading(self) -> None:
        self._load_thread = threading.Thread(
            target=self._load, name="model-load", daemon=True
        )
        self._load_thread.start()

    def _load(self) -> None:
        model_dir = Path(self._settings.model_dir)
        LOGGER.info("Загружаю модель из %s ...", model_dir)
        try:
            tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
            tokenizer.enable_truncation(max_length=self._settings.max_text_length)
            tokenizer.enable_padding(
                pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]"
            )

            session = ort.InferenceSession(
                str(model_dir / "model.onnx"),
                providers=["CPUExecutionProvider"],
            )
            labels = json.loads(
                (model_dir / "labels.json").read_text(encoding="utf-8")
            )
            with self._lock:
                self._tokenizer = tokenizer
                self._session = session
                self._labels = labels
            LOGGER.info(
                "Модель из %s загружена (%s), классы: %s",
                model_dir,
                session.get_providers()[0],
                labels,
            )
        except BaseException as exc:  # noqa: BLE001
            self._load_error = exc
            LOGGER.exception("Не удалось загрузить модель из %s", model_dir)

    def is_ready(self) -> bool:
        return self._session is not None

    def load_error(self) -> BaseException | None:
        return self._load_error

    def labels(self) -> list[str]:
        with self._lock:
            return list(self._labels)

    def predict(self, texts: Sequence[str]) -> tuple[list[str], list[list[float]]]:
        with self._lock:
            tokenizer, session, labels = self._tokenizer, self._session, self._labels
        if tokenizer is None or session is None:
            if self._load_error is not None:
                raise ModelNotReadyError(f"модель не загрузилась: {self._load_error}")
            raise ModelNotReadyError("модель ещё загружается")

        with self._infer_lock:
            encodings = tokenizer.encode_batch(list(texts))
            arrays = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array(
                    [e.attention_mask for e in encodings], dtype=np.int64
                ),
                "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
            }
            feed = {inp.name: arrays[inp.name] for inp in session.get_inputs()}
            logits = session.run(None, feed)[0]
            probabilities = _softmax(logits)

        label_ids = probabilities.argmax(axis=-1)
        return [labels[int(i)] for i in label_ids], probabilities.tolist()
