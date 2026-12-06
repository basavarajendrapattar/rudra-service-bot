"""Zero-dependency SQLite WAL persistence, schema migrations, and transaction manager."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


MIGRATIONS: list[tuple[int, str, str]] = [
    (
        1,
        "initial_enterprise_multi_tenant_schema",
        """
        CREATE TABLE IF NOT EXISTS organizations (
            org_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            slug TEXT UNIQUE NOT NULL,
            industry TEXT NOT NULL DEFAULT 'ecommerce',
            status TEXT NOT NULL DEFAULT 'active',
            config_json TEXT NOT NULL DEFAULT '{}',
            branding_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS users (
            org_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            role TEXT NOT NULL,
            token_digest TEXT NOT NULL,
            display_name TEXT NOT NULL DEFAULT '',
            email TEXT NOT NULL DEFAULT '',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            PRIMARY KEY (org_id, user_id),
            FOREIGN KEY (org_id) REFERENCES organizations(org_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS sessions (
            session_token_hash TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            org_id TEXT NOT NULL,
            role TEXT NOT NULL,
            attributes_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            is_sse_ticket INTEGER NOT NULL DEFAULT 0,
            consumed INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_sessions_org_user ON sessions(org_id, user_id);
        CREATE INDEX IF NOT EXISTS idx_sessions_expires ON sessions(expires_at);

        CREATE TABLE IF NOT EXISTS customers (
            org_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            name TEXT NOT NULL DEFAULT '',
            email TEXT NOT NULL DEFAULT '',
            phone TEXT NOT NULL DEFAULT '',
            tier TEXT NOT NULL DEFAULT 'standard',
            locale TEXT NOT NULL DEFAULT 'en',
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (org_id, customer_id),
            FOREIGN KEY (org_id) REFERENCES organizations(org_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS products (
            org_id TEXT NOT NULL,
            sku TEXT NOT NULL,
            name TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'general',
            price REAL NOT NULL DEFAULT 0.0,
            currency TEXT NOT NULL DEFAULT 'USD',
            stock_qty INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'active',
            specs_json TEXT NOT NULL DEFAULT '{}',
            warranty_days INTEGER NOT NULL DEFAULT 365,
            returnable INTEGER NOT NULL DEFAULT 1,
            return_window_days INTEGER NOT NULL DEFAULT 30,
            tags TEXT NOT NULL DEFAULT '',
            description TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (org_id, sku),
            FOREIGN KEY (org_id) REFERENCES organizations(org_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_products_org_cat ON products(org_id, category);

        CREATE TABLE IF NOT EXISTS orders (
            org_id TEXT NOT NULL,
            order_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            status TEXT NOT NULL,
            payment_status TEXT NOT NULL,
            payment_method_masked TEXT NOT NULL DEFAULT '',
            subtotal REAL NOT NULL DEFAULT 0.0,
            discount REAL NOT NULL DEFAULT 0.0,
            shipping_fee REAL NOT NULL DEFAULT 0.0,
            total_amount REAL NOT NULL DEFAULT 0.0,
            currency TEXT NOT NULL DEFAULT 'USD',
            items_json TEXT NOT NULL DEFAULT '[]',
            shipping_address_masked TEXT NOT NULL DEFAULT '',
            placed_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (org_id, order_id),
            FOREIGN KEY (org_id) REFERENCES organizations(org_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_orders_org_cust ON orders(org_id, customer_id);

        CREATE TABLE IF NOT EXISTS shipments (
            org_id TEXT NOT NULL,
            tracking_number TEXT NOT NULL,
            order_id TEXT NOT NULL,
            carrier TEXT NOT NULL,
            status TEXT NOT NULL,
            estimated_delivery TEXT NOT NULL DEFAULT '',
            delivered_at TEXT NOT NULL DEFAULT '',
            last_location TEXT NOT NULL DEFAULT '',
            events_json TEXT NOT NULL DEFAULT '[]',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (org_id, tracking_number),
            FOREIGN KEY (org_id, order_id) REFERENCES orders(org_id, order_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_shipments_org_order ON shipments(org_id, order_id);

        CREATE TABLE IF NOT EXISTS return_requests (
            return_id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            order_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '',
            request_type TEXT NOT NULL DEFAULT 'refund',
            status TEXT NOT NULL DEFAULT 'requested',
            refund_amount REAL NOT NULL DEFAULT 0.0,
            currency TEXT NOT NULL DEFAULT 'USD',
            policy_notes TEXT NOT NULL DEFAULT '',
            approved_by TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (org_id, order_id) REFERENCES orders(org_id, order_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_returns_org_cust ON return_requests(org_id, customer_id);

        CREATE TABLE IF NOT EXISTS conversation_ops (
            conversation_id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            assigned_agent_id TEXT NOT NULL DEFAULT '',
            ai_paused INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'active',
            priority TEXT NOT NULL DEFAULT 'P3',
            channel TEXT NOT NULL DEFAULT 'web',
            order_ids_json TEXT NOT NULL DEFAULT '[]',
            internal_notes_json TEXT NOT NULL DEFAULT '[]',
            resolution_history_json TEXT NOT NULL DEFAULT '[]',
            updated_at TEXT NOT NULL,
            FOREIGN KEY (org_id) REFERENCES organizations(org_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_conv_ops_org ON conversation_ops(org_id, customer_id);

        CREATE TABLE IF NOT EXISTS ai_prompts (
            org_id TEXT NOT NULL,
            prompt_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            name TEXT NOT NULL,
            system_prompt TEXT NOT NULL,
            tone TEXT NOT NULL DEFAULT 'helpful_concise',
            temperature REAL NOT NULL DEFAULT 0.15,
            top_k INTEGER NOT NULL DEFAULT 3,
            min_confidence REAL NOT NULL DEFAULT 0.35,
            use_semantic INTEGER NOT NULL DEFAULT 1,
            allow_tool_calls INTEGER NOT NULL DEFAULT 1,
            is_active INTEGER NOT NULL DEFAULT 1,
            updated_by TEXT NOT NULL DEFAULT 'system',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (org_id, prompt_id, version),
            FOREIGN KEY (org_id) REFERENCES organizations(org_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS ai_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            org_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL DEFAULT '',
            intent TEXT NOT NULL DEFAULT '',
            provider TEXT NOT NULL DEFAULT 'local',
            model TEXT NOT NULL DEFAULT 'bm25-hybrid',
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            confidence REAL NOT NULL DEFAULT 0.0,
            used_rag INTEGER NOT NULL DEFAULT 0,
            tools_called_json TEXT NOT NULL DEFAULT '[]',
            error TEXT NOT NULL DEFAULT '',
            feedback_rating INTEGER,
            feedback_comment TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_telemetry_org_time ON ai_telemetry(org_id, created_at);

        CREATE TABLE IF NOT EXISTS org_ticket_meta (
            ticket_id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'general',
            assigned_agent_id TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'open',
            priority TEXT NOT NULL DEFAULT 'P3',
            deadline_at TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_org_ticket_org ON org_ticket_meta(org_id, status);
        """,
    ),
]


def hash_token(token: str) -> str:
    """Return a SHA-256 hex digest for credential or session tokens."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Database:
    """Thread-safe SQLite WAL repository with declarative migrations and atomic transactions."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
            timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()
        self._run_migrations()
        self._finalizer = weakref.finalize(self, self._close_quietly, self._conn)

    @staticmethod
    def _close_quietly(conn: sqlite3.Connection) -> None:
        try:
            conn.close()
        except Exception:
            pass

    def _configure_connection(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")

    def _run_migrations(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                """
            )
            applied = {
                int(row["version"])
                for row in self._conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for version, name, sql_script in MIGRATIONS:
                if version in applied:
                    continue
                self._conn.execute("BEGIN IMMEDIATE;")
                try:
                    for stmt in [s.strip() for s in sql_script.split(";") if s.strip()]:
                        self._conn.execute(stmt)
                    self._conn.execute(
                        "INSERT INTO schema_migrations (version, name) VALUES (?, ?)",
                        (version, name),
                    )
                    self._conn.execute("COMMIT;")
                except Exception:
                    self._conn.execute("ROLLBACK;")
                    raise

    def schema_version(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations"
            ).fetchone()
            return int(row["v"]) if row else 0

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute multiple statements atomically inside a WAL IMMEDIATE transaction."""
        with self._lock:
            already_in_tx = self._conn.in_transaction
            if not already_in_tx:
                self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._conn
                if not already_in_tx:
                    self._conn.execute("COMMIT;")
            except Exception:
                if not already_in_tx and self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return cur

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def decode_json_field(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except ValueError:
        return default
