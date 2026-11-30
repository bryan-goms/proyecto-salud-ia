"""Datos iniciales para demostrar la plataforma desde el primer arranque."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np

from database import database_is_empty, get_connection, initialize_database


MEDICATIONS = [
    ("010.000.0101.00", "Paracetamol", "Tableta 500 mg", 280, 22),
    ("010.000.0472.00", "Ibuprofeno", "Tableta 400 mg", 72, 12),
    ("010.000.1904.00", "Amoxicilina", "Cápsula 500 mg", 35, 9),
    ("010.000.0574.00", "Metformina", "Tableta 850 mg", 420, 18),
    ("010.000.1049.00", "Losartán", "Tableta 50 mg", 185, 11),
    ("010.000.1035.00", "Enalapril", "Tableta 10 mg", 48, 8),
    ("010.000.0602.00", "Omeprazol", "Cápsula 20 mg", 110, 10),
    ("010.000.1925.00", "Salbutamol", "Inhalador 100 mcg", 18, 3),
    ("010.000.1095.00", "Diclofenaco", "Tableta 100 mg", 90, 8),
    ("010.000.2505.00", "Insulina NPH", "Frasco ámpula 10 ml", 26, 3),
    ("010.000.0476.00", "Ácido acetilsalicílico", "Tableta 100 mg", 310, 15),
    ("010.000.2180.00", "Loratadina", "Tableta 10 mg", 125, 7),
]

SEED_PATIENTS = [
    ("Ana Martínez Ruiz", 42, "CLN-001", "Fiebre y tos persistente", 38.7, 128, 104, 94, 6, 0, 4, "Amarillo - Atención Prioritaria", 88.0, "En espera", 18),
    ("José Hernández Díaz", 67, "CLN-002", "Dolor torácico y falta de aire", 37.6, 172, 122, 89, 9, 1, 1, "Rojo - Urgencia Inmediata", 96.0, "En espera", 3),
    ("Lucía Torres Gómez", 28, "CLN-003", "Resfriado común", 37.4, 116, 78, 98, 3, 0, 2, "Verde - Consulta General", 91.0, "En espera", 44),
    ("Carlos Sánchez Vega", 54, "CLN-004", "Control de hipertensión", 36.8, 148, 84, 97, 2, 0, 0, "Verde - Consulta General", 84.0, "En espera", 69),
    ("María López Cruz", 34, "CLN-005", "Dolor abdominal", 38.1, 132, 98, 96, 7, 0, 2, "Amarillo - Atención Prioritaria", 86.0, "Atendido", -25),
]


def seed_database() -> None:
    """Puebla la BD solamente si todavía no tiene medicamentos."""
    initialize_database()
    if not database_is_empty():
        return
    rng = np.random.default_rng(24)
    now = datetime.now().replace(second=0, microsecond=0)
    with get_connection() as conn:
        for clave, name, presentation, stock, daily_average in MEDICATIONS:
            cursor = conn.execute(
                "INSERT INTO medications (clave, medicamento, presentacion, stock_actual) VALUES (?, ?, ?, ?)",
                (clave, name, presentation, stock),
            )
            medication_id = cursor.lastrowid
            for offset in range(14, 0, -1):
                amount = max(0, round(rng.normal(daily_average, max(1, daily_average * 0.18))))
                conn.execute(
                    "INSERT INTO consumption_history (medication_id, fecha, cantidad) VALUES (?, ?, ?)",
                    (medication_id, (date.today() - timedelta(days=offset)).isoformat(), amount),
                )
        for index, patient in enumerate(SEED_PATIENTS):
            (name, age, folio, reason, temp, pressure, heart, oxygen, pain, resp, days, triage, confidence, status, minute_offset) = patient
            cursor = conn.execute(
                """INSERT INTO patients (nombre, edad, folio, motivo, temperatura, presion_sistolica,
                   frecuencia_cardiaca, saturacion_oxigeno, nivel_dolor, dificultad_respiratoria,
                   dias_sintomas, triaje, confianza, fecha_registro)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (name, age, folio, reason, temp, pressure, heart, oxygen, pain, resp, days, triage, confidence,
                 (now - timedelta(hours=index + 1)).isoformat(timespec="minutes")),
            )
            conn.execute(
                "INSERT INTO appointments (patient_id, horario, estado) VALUES (?, ?, ?)",
                (cursor.lastrowid, (now + timedelta(minutes=minute_offset)).isoformat(timespec="minutes"), status),
            )
