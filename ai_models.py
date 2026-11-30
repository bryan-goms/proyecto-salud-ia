"""Modelos de inteligencia artificial para la plataforma de salud.

El módulo conserva un entrenamiento reproducible para que el prototipo pueda
ejecutarse localmente sin depender de archivos externos ni de servicios en red.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


FEATURES_TRIAGE = [
    "temperatura",
    "presion_sistolica",
    "frecuencia_cardiaca",
    "saturacion_oxigeno",
    "nivel_dolor",
    "dificultad_respiratoria",
    "dias_sintomas",
]
TRIAGE_LABELS = [
    "Rojo - Urgencia Inmediata",
    "Amarillo - Atención Prioritaria",
    "Verde - Consulta General",
]


def generate_triage_dataset(n_samples: int = 750, random_state: int = 42) -> pd.DataFrame:
    """Crea expedientes sintéticos coherentes para entrenamiento académico.

    Se combinan distribuciones fisiológicas plausibles con una regla clínica
    probabilística. La etiqueta no se usa como condicional en producción: el
    clasificador aprende el patrón a partir de estos expedientes históricos.
    """
    rng = np.random.default_rng(random_state)
    temperature = np.clip(rng.normal(37.2, 1.05, n_samples), 35.0, 41.5)
    systolic = np.clip(rng.normal(122, 24, n_samples), 70, 220)
    heart_rate = np.clip(rng.normal(86, 23, n_samples), 42, 180)
    oxygen = np.clip(rng.normal(96.0, 3.2, n_samples), 78, 100)
    pain = rng.integers(1, 11, n_samples)
    respiratory = rng.binomial(1, 0.18, n_samples)
    symptom_days = rng.integers(0, 15, n_samples)

    # Puntaje de severidad con un pequeño componente aleatorio, parecido a la
    # variabilidad que existe entre valoraciones reales de enfermería.
    severity = (
        np.maximum(0, 92 - oxygen) * 1.35
        + np.maximum(0, heart_rate - 110) * 0.12
        + np.maximum(0, 52 - heart_rate) * 0.16
        + np.maximum(0, temperature - 38.3) * 3.0
        + np.maximum(0, 36.0 - temperature) * 3.2
        + np.maximum(0, systolic - 165) * 0.10
        + np.maximum(0, 90 - systolic) * 0.16
        + pain * 0.38
        + respiratory * 5.2
        + np.maximum(0, symptom_days - 8) * 0.12
        + rng.normal(0, 1.25, n_samples)
    )
    labels = np.where(
        severity >= 9.2,
        TRIAGE_LABELS[0],
        np.where(severity >= 4.4, TRIAGE_LABELS[1], TRIAGE_LABELS[2]),
    )
    data = pd.DataFrame(
        {
            "temperatura": temperature.round(1),
            "presion_sistolica": systolic.round().astype(int),
            "frecuencia_cardiaca": heart_rate.round().astype(int),
            "saturacion_oxigeno": oxygen.round().astype(int),
            "nivel_dolor": pain,
            "dificultad_respiratoria": respiratory,
            "dias_sintomas": symptom_days,
            "triaje": labels,
        }
    )
    return data


@lru_cache(maxsize=1)
def train_triage_model() -> dict[str, Any]:
    """Entrena y evalúa un Random Forest, manteniéndolo en memoria."""
    dataset = generate_triage_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        dataset[FEATURES_TRIAGE],
        dataset["triaje"],
        test_size=0.25,
        random_state=42,
        stratify=dataset["triaje"],
    )
    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=9,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test))
    importances = pd.DataFrame(
        {"caracteristica": FEATURES_TRIAGE, "importancia": model.feature_importances_}
    ).sort_values("importancia", ascending=False)
    return {
        "model": model,
        "accuracy": float(accuracy),
        "dataset": dataset,
        "feature_importances": importances.reset_index(drop=True),
    }


def _clinical_factor_scores(values: dict[str, float], importances: pd.DataFrame) -> list[str]:
    """Formula explicaciones legibles combinando anomalía clínica e importancia."""
    deviations = {
        "temperatura": abs(values["temperatura"] - 37.0) / 1.2,
        "presion_sistolica": max(0, abs(values["presion_sistolica"] - 120) - 20) / 25,
        "frecuencia_cardiaca": max(0, abs(values["frecuencia_cardiaca"] - 78) - 18) / 25,
        "saturacion_oxigeno": max(0, 96 - values["saturacion_oxigeno"]) / 3,
        "nivel_dolor": values["nivel_dolor"] / 5,
        "dificultad_respiratoria": values["dificultad_respiratoria"] * 3,
        "dias_sintomas": values["dias_sintomas"] / 10,
    }
    labels = {
        "temperatura": f"temperatura de {values['temperatura']:.1f} °C",
        "presion_sistolica": f"presión sistólica de {values['presion_sistolica']:.0f} mmHg",
        "frecuencia_cardiaca": f"frecuencia cardiaca de {values['frecuencia_cardiaca']:.0f} lpm",
        "saturacion_oxigeno": f"saturación de oxígeno de {values['saturacion_oxigeno']:.0f}%",
        "nivel_dolor": f"dolor reportado de {values['nivel_dolor']:.0f}/10",
        "dificultad_respiratoria": "presencia de dificultad respiratoria",
        "dias_sintomas": f"{values['dias_sintomas']:.0f} días de síntomas",
    }
    weighted = []
    importance_map = importances.set_index("caracteristica")["importancia"].to_dict()
    for feature in FEATURES_TRIAGE:
        weighted.append((deviations[feature] * importance_map[feature], labels[feature]))
    weighted.sort(reverse=True, key=lambda item: item[0])
    return [label for score, label in weighted[:3] if score > 0.02]


def predict_triage(vitals: dict[str, float]) -> dict[str, Any]:
    """Predice nivel, confianza y factores para una valoración nueva."""
    trained = train_triage_model()
    values = {feature: float(vitals[feature]) for feature in FEATURES_TRIAGE}
    frame = pd.DataFrame([values], columns=FEATURES_TRIAGE)
    model: RandomForestClassifier = trained["model"]
    probabilities = model.predict_proba(frame)[0]
    best_index = int(np.argmax(probabilities))
    category = str(model.classes_[best_index])
    factors = _clinical_factor_scores(values, trained["feature_importances"])
    return {
        "categoria": category,
        "confianza": float(probabilities[best_index] * 100),
        "accuracy": float(trained["accuracy"] * 100),
        "factores": factors or ["signos vitales dentro de parámetros relativamente estables"],
    }


def project_medication_coverage(stock: float, daily_consumption: Iterable[float]) -> dict[str, float | str]:
    """Ajusta una regresión lineal al historial y estima cobertura en días."""
    consumption = np.asarray(list(daily_consumption), dtype=float)
    consumption = consumption[np.isfinite(consumption)]
    if consumption.size == 0:
        consumption = np.array([0.0])
    x = np.arange(consumption.size).reshape(-1, 1)
    model = LinearRegression().fit(x, consumption)
    # Promedio de la proyección de la próxima semana; se limita a cero para no
    # convertir una tendencia descendente en consumo negativo.
    future_days = np.arange(consumption.size, consumption.size + 7).reshape(-1, 1)
    projected_rate = max(0.05, float(np.mean(model.predict(future_days))))
    coverage_days = max(0.0, float(stock)) / projected_rate
    if coverage_days < 5:
        alert = "Crítico"
    elif coverage_days <= 10:
        alert = "Preventivo"
    else:
        alert = "Óptimo"
    return {
        "consumo_proyectado": round(projected_rate, 2),
        "dias_restantes": round(coverage_days, 1),
        "alerta": alert,
        "pendiente_consumo": round(float(model.coef_[0]), 3),
    }
