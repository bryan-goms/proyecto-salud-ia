"""Aplicación Streamlit: gestión y optimización de primer nivel de atención."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from ai_models import FEATURES_TRIAGE, predict_triage, project_medication_coverage, train_triage_model
from database import (
    add_patient,
    get_consumption_history,
    get_inventory,
    get_patient_count,
    get_triage_distribution,
    get_waiting_queue,
    mark_appointment_attended,
    next_available_slot,
    register_inventory_movement,
)
from seed_data import seed_database


TEAM_MEMBERS = (
    "Mauricio Valles Arias · Oswaldo Alfredo Gonzalez Valencia · "
    "Bryan Gómez Prieto · Javier Eduardo López Pérez"
)
TRIAGE_COLORS = {
    "Rojo - Urgencia Inmediata": "#dc2626",
    "Amarillo - Atención Prioritaria": "#d97706",
    "Verde - Consulta General": "#16a34a",
    "Rojo": "#dc2626",
    "Amarillo": "#d97706",
    "Verde": "#16a34a",
}
ALERT_COLORS = {"Crítico": "#dc2626", "Preventivo": "#d97706", "Óptimo": "#16a34a"}


st.set_page_config(
    page_title="Clínica Salud IA", page_icon="🏥", layout="wide", initial_sidebar_state="expanded"
)


@st.cache_data(ttl=30, show_spinner=False)
def enriched_inventory() -> pd.DataFrame:
    """Combina existencias persistidas con proyecciones de regresión lineal."""
    inventory = get_inventory()
    projections = []
    for row in inventory.itertuples(index=False):
        result = project_medication_coverage(row.stock_actual, get_consumption_history(int(row.id)))
        projections.append(result)
    projection_frame = pd.DataFrame(projections)
    return pd.concat([inventory.reset_index(drop=True), projection_frame], axis=1)


def reload_data() -> None:
    enriched_inventory.clear()
    st.rerun()


def alert_message(inventory: pd.DataFrame, queue: pd.DataFrame) -> str:
    red_count = int(queue["triaje"].str.startswith("Rojo").sum()) if not queue.empty else 0
    critical = inventory.loc[inventory["alerta"] == "Crítico", "medicamento"].tolist()
    preventive = inventory.loc[inventory["alerta"] == "Preventivo", "medicamento"].tolist()
    parts = []
    if red_count:
        parts.append(f"{red_count} paciente(s) en código rojo en espera")
    if critical:
        parts.append("desabasto crítico: " + ", ".join(critical))
    if preventive:
        parts.append("revisión preventiva: " + ", ".join(preventive[:3]))
    return " | ".join(parts)


def build_daily_report(inventory: pd.DataFrame, queue: pd.DataFrame) -> pd.DataFrame:
    """Devuelve un CSV tabular que facilita la descarga desde el dashboard."""
    summary = [
        ("Fecha de generación", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Pacientes registrados", get_patient_count()),
        ("Pacientes en espera", len(queue)),
        ("Pacientes rojos en espera", int(queue["triaje"].str.startswith("Rojo").sum()) if not queue.empty else 0),
        ("Medicamentos críticos", int((inventory["alerta"] == "Crítico").sum())),
        ("Medicamentos preventivos", int((inventory["alerta"] == "Preventivo").sum())),
    ]
    headline = pd.DataFrame(summary, columns=["Indicador", "Valor"])
    details = inventory[["clave", "medicamento", "stock_actual", "consumo_proyectado", "dias_restantes", "alerta"]].copy()
    details.columns = ["Indicador", "Valor", "Detalle 1", "Detalle 2", "Detalle 3", "Detalle 4"]
    return pd.concat([headline, pd.DataFrame([{}]), details], ignore_index=True)


def dashboard() -> None:
    st.title("Dashboard Ejecutivo")
    st.caption("Visión operativa en tiempo real de atención, triaje e inventario.")
    inventory, queue = enriched_inventory(), get_waiting_queue()
    waiting = len(queue)
    if waiting:
        parsed_times = pd.to_datetime(queue["horario"])
        average_wait = max(0, int((parsed_times - pd.Timestamp.now()).dt.total_seconds().clip(lower=0).mean() / 60))
    else:
        average_wait = 0
    alerts = int(inventory["alerta"].isin(["Crítico", "Preventivo"]).sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pacientes registrados", get_patient_count())
    k2.metric("Pacientes en espera", waiting)
    k3.metric("Espera promedio estimada", f"{average_wait} min")
    k4.metric("Medicamentos en alerta", alerts, help="Incluye alertas críticas y preventivas.")

    active_alerts = alert_message(inventory, queue)
    if active_alerts:
        st.error(f"⚠️ Alertas activas: {active_alerts}")
    else:
        st.success("Sin alertas prioritarias: operación estable.")

    left, right = st.columns(2)
    with left:
        distribution = get_triage_distribution()
        if distribution.empty:
            st.info("Aún no hay valoraciones de triaje.")
        else:
            figure = px.pie(
                distribution, names="triaje", values="pacientes", hole=0.48,
                color="triaje", color_discrete_map=TRIAGE_COLORS,
                title="Distribución histórica por triaje",
            )
            figure.update_layout(legend_title_text="Nivel")
            st.plotly_chart(figure, use_container_width=True)
    with right:
        coverage = inventory.sort_values("dias_restantes")
        figure = px.bar(
            coverage, x="dias_restantes", y="medicamento", orientation="h",
            color="alerta", color_discrete_map=ALERT_COLORS,
            title="Cobertura proyectada por medicamento",
            labels={"dias_restantes": "Días de cobertura", "medicamento": ""},
        )
        figure.add_vline(x=5, line_dash="dash", line_color="#dc2626", annotation_text="Crítico: 5 días")
        figure.add_vline(x=10, line_dash="dot", line_color="#d97706", annotation_text="Preventivo: 10 días")
        figure.update_layout(showlegend=True, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(figure, use_container_width=True)

    report = build_daily_report(inventory, queue).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Descargar reporte ejecutivo (CSV)", report, "reporte_ejecutivo.csv", "text/csv", use_container_width=False
    )


def triage_view() -> None:
    st.title("Control de Citas y Triaje Inteligente")
    st.caption("La clasificación es una ayuda operativa académica; no sustituye el criterio clínico profesional.")
    with st.form("patient_triage_form", clear_on_submit=True):
        patient_col, vital_col = st.columns(2)
        with patient_col:
            st.subheader("Datos del paciente")
            name = st.text_input("Nombre completo *")
            age = st.number_input("Edad *", min_value=0, max_value=120, value=35, step=1)
            folio = st.text_input("CURP / Folio *", help="Debe ser único para cada paciente.")
            reason = st.text_area("Motivo de consulta *", height=100)
        with vital_col:
            st.subheader("Signos vitales y síntomas")
            temperature = st.number_input("Temperatura (°C)", min_value=34.0, max_value=43.0, value=37.0, step=0.1)
            systolic = st.number_input("Presión sistólica (mmHg)", min_value=50, max_value=250, value=120, step=1)
            heart_rate = st.number_input("Frecuencia cardiaca (lpm)", min_value=30, max_value=220, value=80, step=1)
            oxygen = st.number_input("Saturación de oxígeno (%)", min_value=50, max_value=100, value=97, step=1)
            pain = st.slider("Nivel de dolor", min_value=1, max_value=10, value=3)
            breathing = st.radio("¿Dificultad respiratoria?", ["No", "Sí"], horizontal=True)
            symptom_days = st.number_input("Días con síntomas", min_value=0, max_value=90, value=1, step=1)
        submitted = st.form_submit_button("Clasificar y asignar turno", type="primary", use_container_width=True)
    if submitted:
        if not all([name.strip(), folio.strip(), reason.strip()]):
            st.warning("Completa nombre, CURP/Folio y motivo de consulta.")
        else:
            vitals = {
                "temperatura": temperature, "presion_sistolica": systolic,
                "frecuencia_cardiaca": heart_rate, "saturacion_oxigeno": oxygen,
                "nivel_dolor": pain, "dificultad_respiratoria": 1 if breathing == "Sí" else 0,
                "dias_sintomas": symptom_days,
            }
            prediction = predict_triage(vitals)
            patient = {"nombre": name.strip(), "edad": int(age), "folio": folio.strip().upper(), "motivo": reason.strip(), **vitals,
                       "triaje": prediction["categoria"], "confianza": prediction["confianza"]}
            schedule = next_available_slot(prediction["categoria"])
            try:
                add_patient(patient, schedule)
            except Exception as exc:
                if "UNIQUE" in str(exc).upper():
                    st.error("Ese CURP/Folio ya está registrado. Usa un identificador único.")
                else:
                    st.error(f"No fue posible registrar al paciente: {exc}")
            else:
                color = TRIAGE_COLORS[prediction["categoria"]]
                st.markdown(
                    f"<div style='padding:1rem;border-radius:.5rem;background:{color};color:white'>"
                    f"<b>{prediction['categoria']}</b><br>Confianza del modelo: {prediction['confianza']:.1f}%"
                    f"<br>Turno asignado: {schedule.strftime('%d/%m/%Y %H:%M')}</div>",
                    unsafe_allow_html=True,
                )
                st.write("Factores clínicos relevantes:", ", ".join(prediction["factores"]) + ".")
                st.success("Paciente registrado y turno asignado automáticamente.")

    st.divider()
    st.subheader("Cola de atención")
    queue = get_waiting_queue()
    if queue.empty:
        st.success("No hay pacientes en espera.")
        return
    display = queue.copy()
    display["horario"] = pd.to_datetime(display["horario"]).dt.strftime("%d/%m/%Y %H:%M")
    display["confianza"] = display["confianza"].map(lambda value: f"{value:.1f}%")
    st.dataframe(display.drop(columns=["cita_id"]), use_container_width=True, hide_index=True)
    options = {f"#{row.cita_id} · {row.nombre} · {row.triaje.split(' - ')[0]}": int(row.cita_id) for row in queue.itertuples()}
    selected = st.selectbox("Selecciona al paciente atendido", list(options), key="attended_patient")
    if st.button("Marcar como atendido", type="secondary"):
        mark_appointment_attended(options[selected])
        st.success("Estado actualizado: paciente atendido.")
        reload_data()


def inventory_view() -> None:
    st.title("Inventario Farmacéutico Predictivo")
    st.caption("La regresión lineal usa las salidas de los últimos 14 días para proyectar la cobertura.")
    inventory = enriched_inventory()
    display = inventory[["clave", "medicamento", "presentacion", "stock_actual", "consumo_proyectado", "dias_restantes", "alerta"]].copy()
    display.columns = ["Clave", "Medicamento", "Presentación", "Stock actual", "Consumo diario promedio", "Días restantes (IA)", "Estado"]
    def state_color(value: str) -> str:
        return f"background-color: {ALERT_COLORS[value]}; color: white; font-weight: bold"
    st.dataframe(display.style.map(state_color, subset=["Estado"]), use_container_width=True, hide_index=True)

    st.subheader("Registrar movimiento")
    with st.form("inventory_movement", clear_on_submit=True):
        labels = {f"{row.clave} — {row.medicamento} ({row.stock_actual:g} uds.)": int(row.id) for row in inventory.itertuples()}
        col1, col2, col3 = st.columns(3)
        with col1:
            medicine_label = st.selectbox("Medicamento", list(labels))
        with col2:
            movement_type = st.radio("Tipo", ["Entrada", "Salida"], horizontal=True)
        with col3:
            quantity = st.number_input("Cantidad", min_value=1.0, value=1.0, step=1.0)
        note = st.text_input("Nota / referencia (opcional)")
        movement_submitted = st.form_submit_button("Guardar movimiento", type="primary")
    if movement_submitted:
        try:
            register_inventory_movement(labels[medicine_label], movement_type, float(quantity), note)
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.success(f"{movement_type} registrada. La proyección fue recalculada.")
            reload_data()


def audit_view() -> None:
    st.title("Auditoría y Explicabilidad de IA")
    st.caption("Evidencia académica del entrenamiento y los factores considerados por el clasificador.")
    trained = train_triage_model()
    metric, description = st.columns([1, 3])
    metric.metric("Accuracy de validación", f"{trained['accuracy'] * 100:.1f}%")
    description.info(
        "El modelo es un Random Forest entrenado con 750 expedientes sintéticos y validado con un conjunto separado del 25%. "
        "La precisión describe este conjunto simulado; no es una validación clínica.")

    importance = trained["feature_importances"].sort_values("importancia")
    chart = px.bar(
        importance, x="importancia", y="caracteristica", orientation="h",
        title="Importancia de características del modelo de triaje",
        labels={"importancia": "Importancia relativa", "caracteristica": "Signo o síntoma"},
        color="importancia", color_continuous_scale="Blues",
    )
    chart.update_layout(coloraxis_showscale=False)
    st.plotly_chart(chart, use_container_width=True)
    st.subheader("Vista previa de datos de entrenamiento")
    st.dataframe(trained["dataset"].head(25), use_container_width=True, hide_index=True)
    st.caption("Variables del modelo: " + ", ".join(FEATURES_TRIAGE) + ".")


seed_database()

with st.sidebar:
    st.markdown("# 🏥")
    st.title("Clínica Salud IA")
    st.caption("Primer Nivel de Atención")
    view = st.radio(
        "Navegación",
        ["Dashboard Ejecutivo", "Citas y Triaje", "Inventario Predictivo", "Auditoría de IA"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("MVP universitario · Fundamentos de Inteligencia Artificial")

if view == "Dashboard Ejecutivo":
    dashboard()
elif view == "Citas y Triaje":
    triage_view()
elif view == "Inventario Predictivo":
    inventory_view()
else:
    audit_view()

st.divider()
st.caption(f"Proyecto universitario · Integrantes: {TEAM_MEMBERS}")
