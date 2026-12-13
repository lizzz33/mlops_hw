import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from service.settings import Settings  # noqa: E402

_model_dir = ROOT / Settings.model_dir
if not (_model_dir / "model.onnx").is_file():
    pytest.exit(
        f"нет артефактов модели в {_model_dir}: выполните `make export`",
        returncode=4,
    )
