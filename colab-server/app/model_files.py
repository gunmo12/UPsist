"""Validate local model files without importing GPU libraries or downloading data."""

import json
from pathlib import Path
import struct


def validate_model_folder(folder: str | Path) -> list[Path]:
    root = Path(folder)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"모델 파일이 없거나 비어 있습니다: {path}")
    json.loads((root / "config.json").read_text(encoding="utf-8"))
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        names = sorted(set(index.get("weight_map", {}).values()))
        if not names or any(not isinstance(name, str) or Path(name).name != name for name in names):
            raise ValueError("모델 가중치 인덱스가 올바르지 않습니다.")
    else:
        names = ["model.safetensors"]
    weights = [root / name for name in names]
    for path in weights:
        if not path.is_file():
            raise ValueError(f"가중치 파일이 없습니다: {path}")
        size = path.stat().st_size
        with path.open("rb") as stream:
            raw = stream.read(8)
            if len(raw) != 8:
                raise ValueError(f"가중치 다운로드가 불완전합니다: {path.name}")
            header_size = struct.unpack("<Q", raw)[0]
            if header_size < 2 or header_size > min(100_000_000, size - 8):
                raise ValueError(f"가중치 헤더가 손상됐습니다: {path.name}")
            header = json.loads(stream.read(header_size))
        tensors = [value for key, value in header.items() if key != "__metadata__"]
        if not tensors:
            raise ValueError(f"가중치 텐서가 없습니다: {path.name}")
        end = max(value["data_offsets"][1] for value in tensors)
        if size != 8 + header_size + end:
            raise ValueError(f"가중치 다운로드가 불완전합니다: {path.name}")
    return weights
