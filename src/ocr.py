import os
import hashlib
from pathlib import Path
from functools import lru_cache

import easyocr
from easyocr.config import detection_models, recognition_models

try:
    import torch
except Exception:
    torch = None


def _expected_models():
    return [
        {
            "name": "detector",
            "filename": detection_models["craft"]["filename"],
            "md5": detection_models["craft"]["md5sum"],
            "url": detection_models["craft"]["url"],
        },
        {
            "name": "recognizer",
            "filename": recognition_models["gen2"]["english_g2"]["filename"],
            "md5": recognition_models["gen2"]["english_g2"]["md5sum"],
            "url": recognition_models["gen2"]["english_g2"]["url"],
        },
    ]


def _file_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def inspect_models(model_dir: str | None = None):
    model_path = Path(model_dir or os.getenv("EASYOCR_MODEL_DIR", ".easyocr_models"))
    required = _expected_models()
    missing = []
    corrupt = []

    for model in required:
        file_path = model_path / model["filename"]
        if not file_path.exists():
            missing.append(model["filename"])
            continue
        if _file_md5(file_path) != model["md5"]:
            corrupt.append(model["filename"])

    return {
        "model_dir": str(model_path),
        "missing": missing,
        "corrupt": corrupt,
        "ready": not missing and not corrupt,
    }


def model_download_info():
    return _expected_models()


def repair_models(model_dir: str | None = None):
    model_path = Path(model_dir or os.getenv("EASYOCR_MODEL_DIR", ".easyocr_models"))
    model_path.mkdir(parents=True, exist_ok=True)
    status = inspect_models(str(model_path))
    removed = []
    locked = []

    for filename in status["corrupt"]:
        bad_file = model_path / filename
        if bad_file.exists():
            try:
                bad_file.unlink()
                removed.append(filename)
            except PermissionError:
                locked.append(filename)

    temp_zip = model_path / "temp.zip"
    if temp_zip.exists():
        try:
            temp_zip.unlink()
            removed.append("temp.zip")
        except PermissionError:
            locked.append("temp.zip")

    return {"removed": removed, "locked": locked}


@lru_cache(maxsize=1)
def get_reader():
    use_gpu = bool(torch is not None and torch.cuda.is_available())
    model_dir = os.getenv("EASYOCR_MODEL_DIR", ".easyocr_models")
    download_enabled = os.getenv("EASYOCR_DOWNLOAD_ENABLED", "1").lower() in {
        "1",
        "true",
        "yes",
    }
    model_status = inspect_models(model_dir)
    if not download_enabled and not model_status["ready"]:
        raise FileNotFoundError(
            "EasyOCR models are not ready. "
            f"Missing: {model_status['missing']}, Corrupt: {model_status['corrupt']}"
        )

    return easyocr.Reader(
        ["en"],
        gpu=use_gpu,
        model_storage_directory=model_dir,
        download_enabled=download_enabled,
    )


def read_text(img):
    reader = get_reader()
    result = reader.readtext(img)

    if result:
        return " ".join([res[1] for res in result])

    return "Not Detected"
