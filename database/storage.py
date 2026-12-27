
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


DEFAULT_DB_PATH = Path(__file__).with_name("quant_terminal.db")


def _json_default(value):
    """Convert common scientific Python objects into JSON-compatible data."""

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    if isinstance(value, pd.Series):
        return {
            "index": [str(x) for x in value.index],
            "values": value.tolist(),
            "name": value.name
        }

    if isinstance(value, pd.DataFrame):
        return {
            "index": [str(x) for x in value.index],
            "columns": [str(x) for x in value.columns],
            "data": value.to_numpy().tolist()
        }

    raise TypeError(
        f"Object of type {type(value).__name__} "
        "is not JSON serializable."
    )


def _connect(db_path=DEFAULT_DB_PATH):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row

    return connection


def initialize_database(db_path=DEFAULT_DB_PATH):
    """Create the database tables if they do not already exist."""

    with _connect(db_path) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS research_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                run_type TEXT NOT NULL,
                parameters TEXT NOT NULL,
                results TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS configurations (
                name TEXT PRIMARY KEY,
                settings TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)


def save_research_run(
    name,
    run_type,
    parameters,
    results,
    db_path=DEFAULT_DB_PATH
):
    """Save one research or backtest run."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Run name cannot be empty.")

    if not isinstance(run_type, str) or not run_type.strip():
        raise ValueError("Run type cannot be empty.")

    if not isinstance(parameters, dict):
        raise TypeError("Parameters must be a dictionary.")

    if not isinstance(results, dict):
        raise TypeError("Results must be a dictionary.")

    parameters_json = json.dumps(
        parameters,
        default=_json_default,
        allow_nan=False
    )

    results_json = json.dumps(
        results,
        default=_json_default,
        allow_nan=False
    )

    created_at = datetime.now(timezone.utc).isoformat()

    initialize_database(db_path)

    with _connect(db_path) as connection:

        cursor = connection.execute(
            """
            INSERT INTO research_runs (
                name,
                run_type,
                parameters,
                results,
                created_at
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                name.strip(),
                run_type.strip(),
                parameters_json,
                results_json,
                created_at
            )
        )

        return cursor.lastrowid


def get_research_run(run_id, db_path=DEFAULT_DB_PATH):
    """Retrieve a saved run by its ID."""

    initialize_database(db_path)

    with _connect(db_path) as connection:

        row = connection.execute(
            """
            SELECT *
            FROM research_runs
            WHERE id = ?
            """,
            (run_id,)
        ).fetchone()

    if row is None:
        return None

    return {
        "id": row["id"],
        "name": row["name"],
        "run_type": row["run_type"],
        "parameters": json.loads(row["parameters"]),
        "results": json.loads(row["results"]),
        "created_at": row["created_at"]
    }


def list_research_runs(
    limit=100,
    db_path=DEFAULT_DB_PATH
):
    """List recent saved runs, newest first."""

    if limit <= 0:
        raise ValueError("Limit must be positive.")

    initialize_database(db_path)

    with _connect(db_path) as connection:

        rows = connection.execute(
            """
            SELECT id, name, run_type, created_at
            FROM research_runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    return [dict(row) for row in rows]


def delete_research_run(run_id, db_path=DEFAULT_DB_PATH):
    """Delete a saved run. Returns True if a row was deleted."""

    initialize_database(db_path)

    with _connect(db_path) as connection:

        cursor = connection.execute(
            "DELETE FROM research_runs WHERE id = ?",
            (run_id,)
        )

        return cursor.rowcount > 0


def save_configuration(
    name,
    settings,
    db_path=DEFAULT_DB_PATH
):
    """Save or update a reusable configuration."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Configuration name cannot be empty.")

    if not isinstance(settings, dict):
        raise TypeError("Settings must be a dictionary.")

    settings_json = json.dumps(
        settings,
        default=_json_default,
        allow_nan=False
    )

    updated_at = datetime.now(timezone.utc).isoformat()

    initialize_database(db_path)

    with _connect(db_path) as connection:

        connection.execute(
            """
            INSERT INTO configurations (
                name,
                settings,
                updated_at
            )
            VALUES (?, ?, ?)
            ON CONFLICT(name)
            DO UPDATE SET
                settings = excluded.settings,
                updated_at = excluded.updated_at
            """,
            (
                name.strip(),
                settings_json,
                updated_at
            )
        )


def load_configuration(name, db_path=DEFAULT_DB_PATH):
    """Load a saved configuration by name."""

    initialize_database(db_path)

    with _connect(db_path) as connection:

        row = connection.execute(
            """
            SELECT settings
            FROM configurations
            WHERE name = ?
            """,
            (name,)
        ).fetchone()

    if row is None:
        return None

    return json.loads(row["settings"])
