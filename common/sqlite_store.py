
"""SQLite持久化存储实现"""

import asyncio
import json
import sqlite3
from typing import Any, Dict, Optional, Tuple

from langgraph.store.base import BaseStore, Item


class SQLiteStore(BaseStore):
    """SQLite持久化存储"""

    def __init__(self, db_path: str = "memory_store.db"):
        self.db_path = db_path
        self._db_initialized = False
        # Don't call init_db() here to avoid blocking in async context
        # It will be called on first use

    def _ensure_db_initialized(self):
        """Ensure database is initialized (called on first use)."""
        if not self._db_initialized:
            self.init_db()
            self._db_initialized = True

    async def abatch(self, ops):
        """异步批处理操作"""
        results = []
        for op in ops:
            if op[0] == "get":
                result = await asyncio.to_thread(self._sync_get, op[1], op[2])
                results.append(result)
            elif op[0] == "put":
                await asyncio.to_thread(self._sync_put, op[1], op[2], op[3])
                results.append(None)
        return results

    def batch(self, ops):
        """同步批处理操作"""
        results = []
        for op in ops:
            if op[0] == "get":
                result = self._sync_get(op[1], op[2])
                results.append(result)
            elif op[0] == "put":
                self._sync_put(op[1], op[2], op[3])
                results.append(None)
        return results

    def init_db(self):
        """初始化数据库"""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memory_store (
                    namespace TEXT,
                    key TEXT,
                    value TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (namespace, key)
                )
            """)
            conn.commit()

    def _sync_put(self, namespace: Tuple[str, ...], key: str, value: Dict[str, Any]) -> None:
        """存储数据"""
        self._ensure_db_initialized()
        namespace_str = json.dumps(namespace)
        value_str = json.dumps(value)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO memory_store (namespace, key, value, updated_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            """, (namespace_str, key, value_str))
            conn.commit()

    async def put(self, namespace: Tuple[str, ...], key: str, value: Dict[str, Any]) -> None:
        """存储数据（异步）"""
        await asyncio.to_thread(self._sync_put, namespace, key, value)

    def _sync_get(self, namespace: Tuple[str, ...], key: str) -> Optional[Item]:
        """获取数据"""
        self._ensure_db_initialized()
        namespace_str = json.dumps(namespace)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT value, created_at, updated_at FROM memory_store
                WHERE namespace = ? AND key = ?
            """, (namespace_str, key))
            row = cursor.fetchone()

            if row:
                from datetime import datetime
                value = json.loads(row[0])
                # SQLite CURRENT_TIMESTAMP格式处理
                try:
                    created_at = datetime.fromisoformat(row[1].replace(' ', 'T')) if row[1] else datetime.now()
                    updated_at = datetime.fromisoformat(row[2].replace(' ', 'T')) if row[2] else datetime.now()
                except (ValueError, AttributeError):
                    created_at = datetime.now()
                    updated_at = datetime.now()

                return Item(
                    value=value,
                    key=key,
                    namespace=namespace,
                    created_at=created_at,
                    updated_at=updated_at
                )
            return None

    async def get(self, namespace: Tuple[str, ...], key: str) -> Optional[Item]:
        """获取数据（异步）"""
        return await asyncio.to_thread(self._sync_get, namespace, key)

    def _sync_delete(self, namespace: Tuple[str, ...], key: str) -> None:
        """删除数据"""
        self._ensure_db_initialized()
        namespace_str = json.dumps(namespace)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                DELETE FROM memory_store
                WHERE namespace = ? AND key = ?
            """, (namespace_str, key))
            conn.commit()

    async def delete(self, namespace: Tuple[str, ...], key: str) -> None:
        """删除数据（异步）"""
        await asyncio.to_thread(self._sync_delete, namespace, key)

    def _sync_list_all_memories(self):
        """列出所有记忆（调试用）"""
        self._ensure_db_initialized()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT namespace, key, value, created_at, updated_at
                FROM memory_store
                ORDER BY updated_at DESC
            """)
            return cursor.fetchall()

    async def list_all_memories(self):
        """列出所有记忆（异步，调试用）"""
        return await asyncio.to_thread(self._sync_list_all_memories)
