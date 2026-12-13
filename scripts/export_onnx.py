from __future__ import annotations

import argparse
import json
import pathlib
import sys

DEFAULT_MODEL_ID = "cointegrated/rubert-tiny-sentiment-balanced"
DEFAULT_OUT = "models/rubert-tiny-sentiment"
PARITY_TEXTS = [
    "Этот сервис просто великолепен, большое спасибо!",
    "Поезд прибывает на второй путь, стоянка две минуты.",
    "Ужасное качество, зря потратил деньги.",
]
INPUT_NAMES = ["input_ids", "attention_mask", "token_type_ids"]


def export(model_id: str, out_dir: pathlib.Path) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print(f"Загружаю модель {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    labels = [id2label[i] for i in sorted(id2label)]

    dummy = tokenizer(["тестовый пример"], return_tensors="pt")
    dynamic_axes = {name: {0: "batch", 1: "seq"} for name in INPUT_NAMES}
    dynamic_axes["logits"] = {0: "batch"}

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    print(f"Экспортирую в {onnx_path} ...")
    torch.onnx.export(
        model,
        tuple(dummy[name] for name in INPUT_NAMES),
        onnx_path,
        input_names=INPUT_NAMES,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )

    tokenizer.save_pretrained(out_dir)
    (out_dir / "labels.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Классы: {labels}")

    _check_parity(model, tokenizer, str(onnx_path), out_dir)


def _check_parity(torch_model, hf_tokenizer, onnx_path: str, out_dir: pathlib.Path) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch
    from tokenizers import Tokenizer

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    fast = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    fast.enable_truncation(max_length=512)
    fast.enable_padding(pad_id=fast.token_to_id("[PAD]"), pad_token="[PAD]")
    encodings = fast.encode_batch(PARITY_TEXTS)
    feed = {
        "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
        "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
    }

    encoded = hf_tokenizer(PARITY_TEXTS, padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        torch_probs = torch.softmax(torch_model(**encoded).logits, dim=-1).numpy()

    logits = session.run(None, feed)[0]
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    onnx_probs = exp / exp.sum(axis=-1, keepdims=True)

    max_diff = float(np.abs(torch_probs - onnx_probs).max())
    print(f"Расхождение torch vs ONNX: {max_diff:.2e}")
    if max_diff > 1e-3:
        raise SystemExit("Слишком большое расхождение — экспорт бракованный")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Экспорт модели в ONNX")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    export(args.model_id, pathlib.Path(args.out))
    print("Готово")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
