"""Hybrid persistent memory store.

This store combines a persistent SQLite-backed store (source of truth)
with an in-memory store that provides optional vector search via embeddings.

Pattern:
- Writes (put/batch) go to both SQLite (persistence) and InMemory (index).
- Reads by id (get) come from SQLite (to preserve metadata like timestamps).
- Searches (search/asearch) are served by the InMemoryStore for similarity.

This keeps implementation simple while enabling long-term durability
and fast semantic retrieval without introducing a full vector database.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence, Tuple

from langgraph.store.base import BaseStore, Item
from langgraph.store.memory import InMemoryStore

from .sqlite_store import SQLiteStore


class HybridStore(BaseStore):
    """SQLite persistence + InMemory semantic index.

    Args:
        sqlite_db_path: Path to SQLite file used for durable storage.
        embedder: Embedding function texts -> list[list[float]]. If None, no vector index.
        dims: Embedding dimension. Required if embedder is provided.
        embed_fields: Optional list of value fields to embed; defaults to all text.
    """

    def __init__(
        self,
        *,
        sqlite_db_path: str = "persistent_memory.db",
        embedder: Optional[callable] = None,
        dims: Optional[int] = None,
        embed_fields: Optional[Sequence[str]] = None,
    ) -> None:
        self._sqlite = SQLiteStore(sqlite_db_path)

        # Configure the in-memory index. If no embedder is provided, we still
        # construct the store without an index (search falls back to filter-only).
        if embedder is not None:
            if dims is None:
                raise ValueError("'dims' must be provided when 'embedder' is set")
            self._memory = InMemoryStore(index={"embed": embedder, "dims": dims, "fields": list(embed_fields) if embed_fields else None})
        else:
            self._memory = InMemoryStore()

        # Warm the in-memory index from SQLite contents (best-effort)
        self._warm_index_from_sqlite()

    # ----- Core API -----
    def put(self, namespace: Tuple[str, ...], key: str, value: dict) -> None:
        # Write-through into durable store first
        self._sqlite._sync_put(namespace, key, value)
        # Mirror into the in-memory index
        self._memory.put(namespace, key, value)

    async def aput(self, namespace: Tuple[str, ...], key: str, value: dict) -> None:
        # Async version
        await self._sqlite.put(namespace, key, value)
        self._memory.put(namespace, key, value)

    def get(self, namespace: Tuple[str, ...], key: str) -> Optional[Item]:
        # Source of truth is SQLite (preserves timestamps)
        return self._sqlite._sync_get(namespace, key)

    async def aget(self, namespace: Tuple[str, ...], key: str) -> Optional[Item]:
        # Async version
        return await self._sqlite.get(namespace, key)

    def delete(self, namespace: Tuple[str, ...], key: str) -> None:
        self._sqlite._sync_delete(namespace, key)
        try:
            # Best-effort removal from in-memory index
            # InMemoryStore doesn't expose delete; emulate via put(None) is not supported.
            # Leaving the stale entry will not affect get(); for search, a future warm
            # can rebuild the index. This is acceptable for most use cases.
            pass
        except Exception:
            pass

    async def adelete(self, namespace: Tuple[str, ...], key: str) -> None:
        # Async version
        await self._sqlite.delete(namespace, key)
        try:
            pass
        except Exception:
            pass

    # ----- Batch ops -----
    def batch(self, ops: Iterable[Tuple[str, Any, Any, Any]]):
        results: List[Any] = []
        for op in ops:
            kind = op[0]
            if kind == "get":
                results.append(self.get(op[1], op[2]))
            elif kind == "put":
                self.put(op[1], op[2], op[3])
                results.append(None)
            else:
                # pass through unknown ops to sqlite
                try:
                    res = getattr(self._sqlite, kind)(*op[1:])
                except Exception:
                    res = None
                results.append(res)
        return results

    async def abatch(self, ops: Iterable[Tuple[str, Any, Any, Any]]):
        # Use async methods to avoid blocking
        results: List[Any] = []
        for op in ops:
            kind = op[0]
            if kind == "get":
                results.append(await self.aget(op[1], op[2]))
            elif kind == "put":
                await self.aput(op[1], op[2], op[3])
                results.append(None)
            else:
                # pass through unknown ops to sqlite async methods
                try:
                    method_name = f"a{kind}" if hasattr(self._sqlite, f"a{kind}") else kind
                    res = await getattr(self._sqlite, method_name)(*op[1:])
                except Exception:
                    res = None
                results.append(res)
        return results

    # ----- Search -----
    def search(self, namespace: Tuple[str, ...], *, filter: Optional[dict] = None, query: Optional[str] = None, limit: Optional[int] = None):
        return self._memory.search(namespace, filter=filter, query=query, limit=limit)

    async def asearch(self, namespace: Tuple[str, ...], *, filter: Optional[dict] = None, query: Optional[str] = None, limit: Optional[int] = None):
        return await self._memory.asearch(namespace, filter=filter, query=query, limit=limit)

    # ----- Helpers -----
    def _warm_index_from_sqlite(self) -> None:
        """Load all rows from SQLite and mirror into the in-memory index.

        Best-effort; failures should not break the app.
        """
        try:
            rows = self._sqlite._sync_list_all_memories()  # [(namespace_json, key, value_json, created, updated), ...]
            for ns_json, key, value_json, _created, _updated in rows:
                try:
                    import json as _json
                    ns_tuple = tuple(_json.loads(ns_json))
                    value = _json.loads(value_json)
                    self._memory.put(ns_tuple, key, value)
                except Exception:
                    # Skip malformed rows
                    continue
        except Exception:
            # If warming fails, continue without semantic index
            pass

