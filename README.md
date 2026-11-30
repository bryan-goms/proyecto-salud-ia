# Plataforma de Gestión y Optimización del Primer Nivel de Atención

MVP universitario para la materia **Fundamentos de Inteligencia Artificial**. La aplicación centraliza la valoración inicial de pacientes, la asignación de turnos y el inventario farmacéutico en clínicas comunitarias de primer nivel.

> Nota académica: las predicciones son apoyo operativo de demostración; no sustituyen la valoración de profesionales de la salud ni protocolos clínicos oficiales.

## Problemática y objetivo

Las clínicas comunitarias suelen enfrentar saturación en admisión, tiempos de espera poco predecibles y desabasto de medicamentos esenciales. Esta plataforma propone una respuesta centralizada basada en datos para:

- Clasificar pacientes mediante triaje predictivo y priorizar sus turnos.
- Estimar los días de cobertura de cada medicamento usando su consumo reciente.
- Mostrar alertas, indicadores ejecutivos y un reporte descargable para la toma de decisiones.

## Arquitectura

```text
app.py              Interfaz Streamlit y cuatro módulos operativos
ai_models.py        Modelos de Machine Learning y explicabilidad
database.py         Esquema SQLite y operaciones CRUD
seed_data.py        Datos semilla realistas para una demostración inmediata
clinica_salud.db    Base de datos local (se genera automáticamente)
```

La información se persiste en SQLite. En el primer arranque, `seed_data.py` crea el archivo `clinica_salud.db`, carga medicamentos de cuadro básico y catorce días de consumo histórico, además de una cola inicial de pacientes.

## Modelos de Inteligencia Artificial

### 1. Clasificador de triaje

`ai_models.py` genera de forma reproducible 750 expedientes sintéticos clínicamente plausibles con temperatura, presión sistólica, frecuencia cardiaca, saturación de oxígeno, dolor, dificultad respiratoria y días de síntomas. Un `RandomForestClassifier` de scikit-learn se entrena con 75% de los datos y se evalúa con el 25% restante.

El modelo devuelve una de las tres clases requeridas, la confianza de `predict_proba` y factores explicativos calculados a partir de la importancia de características y la anomalía de los signos vitales:

- **Rojo — Urgencia Inmediata:** 0–10 min.
- **Amarillo — Atención Prioritaria:** 15–30 min.
- **Verde — Consulta General:** 45–90 min.

La sección “Auditoría de IA” presenta la precisión de validación, la gráfica de `feature_importances_` y una muestra del conjunto de entrenamiento.

### 2. Predictor de desabasto farmacéutico

Por cada medicamento, una `LinearRegression` ajusta las salidas diarias históricas de los últimos catorce días. El promedio de la proyección de los siguientes siete días define el consumo estimado; al dividir el stock actual entre esa tasa se obtienen los días de cobertura. Las alertas son:

- **Crítico:** menos de 5 días.
- **Preventivo:** de 5 a 10 días.
- **Óptimo:** más de 10 días.

Las entradas y salidas cambian el stock al instante; una salida también actualiza el historial de consumo del día para la siguiente proyección.

## Módulos de la aplicación

1. **Dashboard Ejecutivo:** KPI, alertas de código rojo y desabasto, gráficas Plotly y descarga de CSV.
2. **Citas y Triaje:** captura de signos vitales, predicción, turno automático y atención de cola priorizada.
3. **Inventario Predictivo:** cobertura estimada por medicamento y registro de movimientos.
4. **Auditoría de IA:** precisión, importancia de variables y datos de entrenamiento.

## Instalación y ejecución

Requiere **Python 3.10 o superior**.

```bash
git clone <URL_DEL_REPOSITORIO>
cd <CARPETA_DEL_REPOSITORIO>
python -m venv .venv
```

Activación del entorno virtual:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Instala las dependencias y arranca la aplicación:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit abrirá la aplicación en `http://localhost:8501`. No se necesita configuración adicional: la base de datos y los datos de demostración se generan automáticamente en el primer inicio.

## Integrantes

- Mauricio Valles Arias
- Oswaldo Alfredo Gonzalez Valencia
- Bryan Gómez Prieto
- Javier Eduardo López Pérez
