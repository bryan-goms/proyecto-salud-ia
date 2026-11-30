"""Persistencia SQLite y operaciones CRUD de la plataforma."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

DATABASE_PATH = Path(__file__).resolve().parent / "clinica_salud.db"


def get_connection() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nombre TEXT NOT NULL,
                edad INTEGER NOT NULL,
                folio TEXT NOT NULL UNIQUE,
                motivo TEXT NOT NULL,
                temperatura REAL NOT NULL,
                presion_sistolica INTEGER NOT NULL,
                frecuencia_cardiaca INTEGER NOT NULL,
                saturacion_oxigeno INTEGER NOT NULL,
                nivel_dolor INTEGER NOT NULL,
                dificultad_respiratoria INTEGER NOT NULL,
                dias_sintomas INTEGER NOT NULL,
                triaje TEXT NOT NULL,
                confianza REAL NOT NULL,
                fecha_registro TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL,
                horario TEXT NOT NULL,
                estado TEXT NOT NULL DEFAULT 'En espera',
                FOREIGN KEY(patient_id) REFERENCES patients(id)
            );
            CREATE TABLE IF NOT EXISTS medications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                clave TEXT NOT NULL UNIQUE,
                medicamento TEXT NOT NULL,
                presentacion TEXT NOT NULL,
                stock_actual REAL NOT NULL CHECK(stock_actual >= 0)
            );
            CREATE TABLE IF NOT EXISTS inventory_movements (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                medication_id INTEGER NOT NULL,
                tipo TEXT NOT NULL CHECK(tipo IN ('Entrada', 'Salida')),
                cantidad REAL NOT NULL CHECK(cantidad > 0),
                fecha TEXT NOT NULL,
                nota TEXT,
                FOREIGN KEY(medication_id) REFERENCES medications(id)
            );
            CREATE TABLE IF NOT EXISTS consumption_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                medication_id INTEGER NOT NULL,
                fecha TEXT NOT NULL,
                cantidad REAL NOT NULL CHECK(cantidad >= 0),
                FOREIGN KEY(medication_id) REFERENCES medications(id),
                UNIQUE(medication_id, fecha)
            );
            """
        )


def database_is_empty() -> bool:
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM medications").fetchone()[0] == 0


def add_patient(patient: dict[str, Any], scheduled_time: datetime) -> int:
    fields = [
        "nombre", "edad", "folio", "motivo", "temperatura", "presion_sistolica",
        "frecuencia_cardiaca", "saturacion_oxigeno", "nivel_dolor",
        "dificultad_respiratoria", "dias_sintomas", "triaje", "confianza",
    ]
    with get_connection() as conn:
        cursor = conn.execute(
            f"INSERT INTO patients ({', '.join(fields)}, fecha_registro) VALUES ({', '.join('?' for _ in fields)}, ?)",
            [patient[field] for field in fields] + [datetime.now().isoformat(timespec="minutes")],
        )
        patient_id = int(cursor.lastrowid)
        conn.execute(
            "INSERT INTO appointments (patient_id, horario, estado) VALUES (?, ?, 'En espera')",
            (patient_id, scheduled_time.isoformat(timespec="minutes")),
        )
    return patient_id


def next_available_slot(triage: str) -> datetime:
    """Da un turno secuencial con separación según prioridad clínica."""
    minutes_by_level = {"Rojo": 5, "Amarillo": 15, "Verde": 25}
    priority = next((key for key in minutes_by_level if triage.startswith(key)), "Verde")
    now = datetime.now().replace(second=0, microsecond=0)
    with get_connection() as conn:
        last = conn.execute(
            "SELECT MAX(horario) FROM appointments WHERE estado = 'En espera'"
        ).fetchone()[0]
    base = max(now, datetime.fromisoformat(last)) if last else now
    return base + timedelta(minutes=minutes_by_level[priority])


def get_waiting_queue() -> pd.DataFrame:
    query = """
        SELECT a.id AS cita_id, p.nombre, p.edad, p.folio, p.motivo, p.triaje,
               p.confianza, a.horario, a.estado
        FROM appointments a JOIN patients p ON p.id = a.patient_id
        WHERE a.estado = 'En espera'
        ORDER BY CASE
            WHEN p.triaje LIKE 'Rojo%' THEN 1
            WHEN p.triaje LIKE 'Amarillo%' THEN 2 ELSE 3 END, a.horario
    """
    with get_connection() as conn:
        return pd.read_sql_query(query, conn)


def mark_appointment_attended(appointment_id: int) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE appointments SET estado = 'Atendido' WHERE id = ?", (appointment_id,))


def get_patient_count() -> int:
    with get_connection() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0])


def get_triage_distribution() -> pd.DataFrame:
    with get_connection() as conn:
        return pd.read_sql_query(
            "SELECT triaje, COUNT(*) AS pacientes FROM patients GROUP BY triaje", conn
        )


def get_inventory() -> pd.DataFrame:
    with get_connection() as conn:
        return pd.read_sql_query(
            "SELECT id, clave, medicamento, presentacion, stock_actual FROM medications ORDER BY medicamento", conn
        )


def get_consumption_history(medication_id: int, days: int = 14) -> list[float]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT cantidad FROM consumption_history WHERE medication_id = ? "
            "ORDER BY fecha DESC LIMIT ?", (medication_id, days)
        ).fetchall()
    return list(reversed([float(row[0]) for row in rows]))


def get_medication_by_id(medication_id: int) -> sqlite3.Row | None:
    with get_connection() as conn:
        return conn.execute("SELECT * FROM medications WHERE id = ?", (medication_id,)).fetchone()


def register_inventory_movement(medication_id: int, movement_type: str, quantity: float, note: str = "") -> None:
    if movement_type not in {"Entrada", "Salida"}:
        raise ValueError("El tipo de movimiento debe ser Entrada o Salida.")
    if quantity <= 0:
        raise ValueError("La cantidad debe ser mayor que cero.")
    with get_connection() as conn:
        medicine = conn.execute("SELECT stock_actual FROM medications WHERE id = ?", (medication_id,)).fetchone()
        if medicine is None:
            raise ValueError("Medicamento no encontrado.")
        delta = quantity if movement_type == "Entrada" else -quantity
        new_stock = float(medicine[0]) + delta
        if new_stock < 0:
            raise ValueError("La salida solicitada excede el stock disponible.")
        now = datetime.now()
        conn.execute("UPDATE medications SET stock_actual = ? WHERE id = ?", (new_stock, medication_id))
        conn.execute(
            "INSERT INTO inventory_movements (medication_id, tipo, cantidad, fecha, nota) VALUES (?, ?, ?, ?, ?)",
            (medication_id, movement_type, quantity, now.isoformat(timespec="minutes"), note.strip()),
        )
        if movement_type == "Salida":
            today = now.date().isoformat()
            conn.execute(
                "INSERT INTO consumption_history (medication_id, fecha, cantidad) VALUES (?, ?, ?) "
                "ON CONFLICT(medication_id, fecha) DO UPDATE SET cantidad = cantidad + excluded.cantidad",
                (medication_id, today, quantity),
            )
