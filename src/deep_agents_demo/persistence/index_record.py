"""Which embedding model made an index. Vectors of two models can't be compared, even when they
have the same size, so each index has a small JSON file beside it that names its model."""
import json
import os
from pathlib import Path

MEMORIES, DOCUMENTS = "memory_index.json", "document_index.json"


def write_record(path: Path, model: str, dimensions: int) -> None:
    fresh = path.with_suffix(".tmp")
    fresh.write_text(json.dumps({"model": model, "dimensions": dimensions}), encoding="utf-8")
    os.replace(fresh, path)


def made_by_another(path: Path, model: str, dimensions: int, size: int) -> str | None:
    """What made the index, when it isn't ``model`` with ``dimensions``; else None. ``size`` is the
    index's own vector size: all there is to compare for an index older than these records."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        made, width = str(record["model"]), int(record["dimensions"])
    except (OSError, ValueError, KeyError, TypeError):
        return None if size == dimensions else f"another model ({size} numbers per text, not {dimensions})"
    return None if (made, width, size) == (model, dimensions, dimensions) else made
