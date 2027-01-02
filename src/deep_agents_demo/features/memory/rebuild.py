"""Index the saved memories again, for another embedding model.

The new index is built beside the old one from the texts saved in it, read back and compared, and
only then put in its place. The old one is kept, in a folder with the date. Until the swap, nothing
of the old index changes, so a failure or a stop leaves the memories as they were.
"""
import shutil
from datetime import datetime
from pathlib import Path

from qdrant_client import QdrantClient, models

from deep_agents_demo.features.memory.service import COLLECTION, ENTITIES, VECTORS
from deep_agents_demo.persistence.index_record import MEMORIES, write_record

PAGE = 64


class RebuildError(Exception):
    """The memories can't be indexed again; the message is written for the user."""


def _open(folder: Path) -> QdrantClient:
    try:
        return QdrantClient(path=str(folder))
    except RuntimeError as error:
        if "already accessed" in str(error):
            raise RebuildError("The memories are in use. Close the app, then try again.") from None
        raise


def _pages(client: QdrantClient, collection: str, vectors: bool):
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=PAGE, offset=offset, with_payload=True, with_vectors=vectors)
        if points:
            yield points
        if offset is None:
            return


def count_memories(data: Path) -> int:
    """How many memories are saved, of every user."""
    if not (data / VECTORS).is_dir():
        return 0
    client = _open(data / VECTORS)
    try:
        return client.count(COLLECTION).count if client.collection_exists(COLLECTION) else 0
    finally:
        client.close()


def _copy(old: QdrantClient, new: QdrantClient, collection: str, embeddings, dimensions: int) -> None:
    """One collection with new dense vectors; ids, payloads and keyword vectors stay as they are."""
    params = old.get_collection(collection).config.params
    dense = params.vectors
    if not isinstance(dense, models.VectorParams):
        raise RebuildError(f"The index {collection} has a layout this version doesn't know.")
    new.create_collection(collection, vectors_config=dense.model_copy(update={"size": dimensions}),
                          sparse_vectors_config=params.sparse_vectors)
    for points in _pages(old, collection, vectors=True):
        texts = [(p.payload or {}).get("data") for p in points]
        if not all(isinstance(text, str) and text for text in texts):
            raise RebuildError("A saved memory has no text, so it can't be indexed again.")
        fresh = embeddings.embed_documents(texts)
        if any(len(vector) != dimensions for vector in fresh):
            raise RebuildError(f"The model gives {len(fresh[0])} numbers per text: set EMBEDDING_DIMENSIONS to that.")
        new.upsert(collection, wait=True, points=[models.PointStruct(
            id=p.id, payload=p.payload,
            vector={**(p.vector if isinstance(p.vector, dict) else {}), "": vector})
            for p, vector in zip(points, fresh, strict=True)])


def _contents(client: QdrantClient, collection: str) -> dict:
    return {p.id: p.payload for points in _pages(client, collection, vectors=False) for p in points}


def rebuild_memories(data: Path, embeddings, model: str, dimensions: int) -> tuple[int, Path]:
    """Index every user's memories again with ``embeddings``. Returns how many, and where the old index is."""
    folder, fresh = data / VECTORS, data / f"{VECTORS}.new"
    backup = data / f"{VECTORS}.before-{datetime.now():%Y-%m-%d-%H%M%S}"
    if fresh.exists():  # left by a rebuild that was stopped; never in use
        shutil.rmtree(fresh)
    old = _open(folder)
    try:
        new = _open(fresh)
        try:
            names = {c.name for c in old.get_collections().collections}
            if names - {COLLECTION, ENTITIES}:
                raise RebuildError("The memory index holds something this version doesn't know; nothing was changed.")
            for name in sorted(names):
                _copy(old, new, name, embeddings, dimensions)
        finally:
            new.close()
        new = _open(fresh)  # opened again: what was really saved is compared
        try:
            if any(_contents(old, name) != _contents(new, name) for name in names):
                raise RebuildError("The new index is not complete; the old one is still in place.")
            count = new.count(COLLECTION).count if COLLECTION in names else 0
        finally:
            new.close()
    except BaseException:
        old.close()
        shutil.rmtree(fresh, ignore_errors=True)
        raise
    old.close()
    folder.rename(backup)
    try:
        fresh.rename(folder)
    except OSError:
        backup.rename(folder)
        raise
    write_record(data / MEMORIES, model, dimensions)
    return count, backup
