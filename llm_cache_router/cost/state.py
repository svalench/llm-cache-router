"""Small optional SQLite ledger for multiple workers on one host."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime


class BudgetExceededError(RuntimeError):
    pass


def periods() -> tuple[str, str]:
    today = datetime.now(UTC).date().isoformat()
    return today, today[:7]


class SQLiteState:
    def __init__(self, path: str):
        if not path or path == ":memory:":
            raise ValueError("state_path must be a persistent SQLite filename")
        self.path = path
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS router_spend(period TEXT PRIMARY KEY, spent REAL NOT NULL, held REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS router_latency(model TEXT PRIMARY KEY, ms REAL NOT NULL)"
            )

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=0.5)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def change(
        self,
        dates: tuple[str, str],
        *,
        spent: float = 0,
        held: float = 0,
        limits: dict | None = None,
    ) -> tuple[float, float]:
        totals = []
        with self.transaction() as db:
            for period, key in zip(dates, ("daily_usd", "monthly_usd"), strict=True):
                db.execute("INSERT OR IGNORE INTO router_spend VALUES (?,0,0)", (period,))
                used, pending = db.execute(
                    "SELECT spent,held FROM router_spend WHERE period=?", (period,)
                ).fetchone()
                if limits and key in limits and used + pending + held > float(limits[key]):
                    raise BudgetExceededError(f"Estimated request exceeds {key}")
                db.execute(
                    "UPDATE router_spend SET spent=spent+?,held=max(0,held+?) WHERE period=?",
                    (spent, held, period),
                )
                totals.append(used + spent)
        return totals[0], totals[1]

    def read(self) -> tuple[float, float]:
        day, month = periods()
        with closing(sqlite3.connect(self.path, timeout=0.5)) as db:
            values = dict(
                db.execute(
                    "SELECT period,spent FROM router_spend WHERE period IN (?,?)", (day, month)
                )
            )
        return values.get(day, 0.0), values.get(month, 0.0)

    def observe(self, key: str, latency: int) -> None:
        with self.transaction() as db:
            db.execute(
                "INSERT INTO router_latency VALUES (?,?) ON CONFLICT(model) DO UPDATE SET ms=0.8*ms+0.2*excluded.ms",
                (key, latency),
            )

    def latencies(self) -> dict[str, float]:
        with closing(sqlite3.connect(self.path, timeout=0.5)) as db:
            return dict(db.execute("SELECT model,ms FROM router_latency"))
