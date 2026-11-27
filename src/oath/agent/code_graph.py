"""Optional MIT NaturalCC-Style CodeGraph & Event-Sourced Local Agent Harness (`src/oath/agent/`).

Per Section 2.1 (`CGCL-codes/naturalcc` audit): NaturalCC is NOT ingested as training text;
instead, we adapt its clean AST symbol graph indexing + SQLite event-sourced tool-loop pattern
as an optional local code-navigation harness on top of `oath-runtime`.
"""

from __future__ import annotations

import ast
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SymbolNode:
    file_path: str
    symbol_name: str
    kind: str  # "function" | "class" | "interface" | "struct"
    start_line: int
    end_line: int
    signature: str


class LocalCodeGraph:
    """Lightweight multi-language symbol indexer + SQLite event-sourced agent trace store."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.conn = sqlite3.connect(str(db_path))
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS symbols (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL,
                symbol_name TEXT NOT NULL,
                kind TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                signature TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(symbol_name);

            CREATE TABLE IF NOT EXISTS agent_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                session_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def index_repository(self, root_dir: str | Path) -> int:
        root = Path(root_dir)
        inserted = 0
        for path in sorted(root.rglob("*")):
            if not path.is_file() or any(part.startswith(".") for part in path.parts):
                continue
            rel = path.relative_to(root).as_posix()
            if path.suffix == ".py":
                inserted += self._index_python_file(path, rel)
            elif path.suffix in (".ts", ".tsx", ".rs", ".cpp", ".hpp"):
                inserted += self._index_regex_symbols(path, rel)
        self.conn.commit()
        return inserted

    def _index_python_file(self, path: Path, rel: str) -> int:
        try:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src)
        except Exception:
            return 0
        count = 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                sig = f"{kind} {node.name}"
                self.conn.execute(
                    "INSERT INTO symbols(file_path, symbol_name, kind, start_line, end_line, signature) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (rel, node.name, kind, node.lineno, end_ln, sig),
                )
                count += 1
        return count

    def _index_regex_symbols(self, path: Path, rel: str) -> int:
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            return 0
        pattern = re.compile(
            r"^\s*(?:export\s+)?(?:async\s+)?(?:pub\s+)?(function|class|interface|struct|fn)\s+([A-Za-z_]\w*)"
        )
        count = 0
        for idx, line in enumerate(lines, start=1):
            m = pattern.match(line)
            if m:
                kind, name = m.group(1), m.group(2)
                self.conn.execute(
                    "INSERT INTO symbols(file_path, symbol_name, kind, start_line, end_line, signature) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (rel, name, kind, idx, idx, line.strip()[:160]),
                )
                count += 1
        return count

    def query_symbol(self, name_prefix: str, limit: int = 20) -> list[SymbolNode]:
        cur = self.conn.execute(
            "SELECT file_path, symbol_name, kind, start_line, end_line, signature "
            "FROM symbols WHERE symbol_name LIKE ? ORDER BY symbol_name LIMIT ?",
            (f"{name_prefix}%", limit),
        )
        return [SymbolNode(*row) for row in cur.fetchall()]

    def append_event(self, session_id: str, event_type: str, payload: dict[str, object]) -> int:
        cur = self.conn.execute(
            "INSERT INTO agent_events(ts, session_id, event_type, payload_json) VALUES (?, ?, ?, ?)",
            (time.time(), session_id, event_type, json.dumps(payload)),
        )
        self.conn.commit()
        return int(cur.lastrowid or 0)
