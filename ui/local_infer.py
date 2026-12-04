"""Predicción local de los cuatro modelos de KEPLER."""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUTA_MODELOS = os.path.join(ROOT, "modelos", "locales.joblib")
RUTA_RESULTADOS = os.path.join(ROOT, "resultados")
def _ruta_entrenamiento():
    nombre = "Excel listo kepler 3.xlsx"
    for carpeta in (ROOT, os.path.join(ROOT, "datos"), os.path.dirname(ROOT)):
        ruta = os.path.join(carpeta, nombre)
        if os.path.isfile(ruta):
            return ruta
    return os.path.join(ROOT, nombre)


RUTA_ENTRENAMIENTO = _ruta_entrenamiento()

FEATURES = [
    "kg_de_explosivos_tronadura",
    "kg_de_explosivos_destressing",
    "ucs_mpa",
    "modulo_de_young_gpa",
    "razon_poisson",
    "puntaje",
    "largo_real",
    "area_teorica_m2",
    "volumen_excavado_m3",
]

NOMBRES_VARIABLES = {
    "kg_de_explosivos_tronadura": "Kg explosivos tronadura",
    "kg_de_explosivos_destressing": "Kg explosivos destressing",
    "ucs_mpa": "UCS (MPa)",
    "modulo_de_young_gpa": "Módulo de Young (GPa)",
    "razon_poisson": "Razón de Poisson",
    "puntaje": "Puntaje",
    "largo_real": "Largo real",
    "area_teorica_m2": "Área teórica (m²)",
    "volumen_excavado_m3": "Volumen excavado (m³)",
}

_ALIASES = {
    "kg_de_explosivos_tronadura": ("kg. de explosivos", "kg de explosivos"),
    "kg_de_explosivos_destressing": ("kg. de explosivos d", "explosivos d"),
    "ucs_mpa": ("ucs",),
    "modulo_de_young_gpa": ("young",),
    "razon_poisson": ("poisson",),
    "puntaje": ("puntaje",),
    "largo_real": ("largo real",),
    "area_teorica_m2": ("area teorica", "área teórica"),
    "volumen_excavado_m3": ("volumen",),
}


def _limpiar(texto):
    return " ".join(str(texto).replace("\n", " ").lower().split())


def _columnas_entrenamiento(df):
    nombres = {_limpiar(c): c for c in df.columns}
    mapa = {}
    for destino, alias in _ALIASES.items():
        encontrado = None
        for clave, original in nombres.items():
            if destino == "kg_de_explosivos_tronadura" and clave.endswith(" d"):
                continue
            if destino == "volumen_excavado_m3" and "total" in clave:
                continue
            if any(a in clave for a in alias):
                encontrado = original
                break
        if encontrado is None:
            raise RuntimeError(f"Falta la columna de entrenamiento para {destino}")
        mapa[destino] = encontrado
    objetivo = None
    for clave, original in nombres.items():
        if "cumulative_mo" in clave or "momento" in clave:
            objetivo = original
            break
    if objetivo is None:
        raise RuntimeError("El Excel de entrenamiento no tiene el momento sísmico.")
    return mapa, objetivo


def _entrenar():
    if XGBRegressor is None:
        raise RuntimeError("Falta xgboost para el modelo local.")
    bruto = pd.read_excel(RUTA_ENTRENAMIENTO, sheet_name="Hoja1")
    mapa, objetivo = _columnas_entrenamiento(bruto)
    datos = pd.DataFrame({destino: pd.to_numeric(bruto[origen], errors="coerce") for destino, origen in mapa.items()})
    datos["mo"] = pd.to_numeric(bruto[objetivo], errors="coerce")
    datos = datos.replace([np.inf, -np.inf], np.nan).dropna()
    datos = datos[datos["mo"] > 0]
    if len(datos) < 30:
        raise RuntimeError("No hay suficientes filas para entrenar los modelos locales.")

    X = datos[FEATURES]
    y = np.log10(datos["mo"].to_numpy())
    medianas = X.median()
    escalador = StandardScaler().fit(X)
    X_red = escalador.transform(X)
    redes = {
        "feedforward": MLPRegressor(
            hidden_layer_sizes=(8,),
            alpha=10.0,
            learning_rate_init=0.01,
            max_iter=4000,
            random_state=42,
        ),
        "mixed": MLPRegressor(
            hidden_layer_sizes=(16, 8),
            alpha=1.0,
            learning_rate_init=0.005,
            max_iter=4000,
            random_state=7,
        ),
    }
    for modelo in redes.values():
        modelo.fit(X_red, y)
    modelos = {
        **redes,
        "xgboost": XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=1,
        ),
        "bayesian": BayesianRidge(),
    }
    modelos["xgboost"].fit(X, y)
    modelos["bayesian"].fit(X, y)

    os.makedirs(os.path.dirname(RUTA_MODELOS), exist_ok=True)
    joblib.dump(
        {
            "models": modelos,
            "redes": list(redes),
            "scaler": escalador,
            "features": FEATURES,
            "medians": medianas.to_dict(),
            "y_min": float(y.min()),
            "y_max": float(y.max()),
        },
        RUTA_MODELOS,
    )
    return joblib.load(RUTA_MODELOS)


def cargar_modelos():
    if os.path.isfile(RUTA_MODELOS):
        return joblib.load(RUTA_MODELOS)
    if not os.path.isfile(RUTA_ENTRENAMIENTO):
        raise FileNotFoundError(
            "No está el Excel de entrenamiento junto a esta carpeta: Excel listo kepler 3.xlsx"
        )
    return _entrenar()


def predecir(df, modelos):
    paquete = cargar_modelos()
    trabajo = df.copy()
    for columna in paquete["features"]:
        if columna not in trabajo.columns:
            trabajo[columna] = np.nan
        trabajo[columna] = pd.to_numeric(trabajo[columna], errors="coerce")
        trabajo[columna] = trabajo[columna].fillna(paquete["medians"][columna])
    if "n_disparo" in trabajo.columns:
        disparos = pd.to_numeric(trabajo["n_disparo"], errors="coerce")
    else:
        disparos = pd.Series(np.arange(1, len(trabajo) + 1), index=trabajo.index)
    disparos = disparos.fillna(pd.Series(np.arange(1, len(trabajo) + 1), index=trabajo.index))

    X = trabajo[paquete["features"]]
    X_red = paquete["scaler"].transform(X)
    piso = paquete["y_min"] - 0.5
    techo = paquete["y_max"] + 0.5
    filas = []
    for nombre in modelos:
        if nombre not in paquete["models"]:
            continue
        entrada = X_red if nombre in paquete.get("redes", []) else X
        log_mo = np.clip(np.asarray(paquete["models"][nombre].predict(entrada), dtype=float), piso, techo)
        mw = (2.0 / 3.0) * log_mo - 6.21
        for disparo, valor in zip(disparos.to_numpy(), mw):
            filas.append(
                {
                    "n_disparo": disparo,
                    "estimacion": float(valor),
                    "modelo": nombre,
                }
            )
    return pd.DataFrame(filas)


def _peso_conexiones(coefs):
    acumulado = np.asarray(coefs[0], dtype=float)
    for capa in coefs[1:]:
        acumulado = acumulado @ np.asarray(capa, dtype=float)
    return acumulado.ravel()


def pesos_variables(nombre):
    """Peso que el modelo asignó a cada variable de la predicción."""
    paquete = cargar_modelos()
    if nombre not in paquete["models"]:
        raise KeyError(nombre)
    modelo = paquete["models"][nombre]
    variables = list(paquete["features"])
    if nombre == "bayesian":
        escala = np.asarray(paquete["scaler"].scale_, dtype=float)
        peso = np.asarray(modelo.coef_, dtype=float) * escala
        nota = (
            "Peso del modelo bayesiano: cuánto cambia el log10 del momento "
            "si esa variable sube una desviación estándar. Positivo sube la predicción."
        )
    elif nombre == "xgboost":
        peso = np.asarray(modelo.feature_importances_, dtype=float)
        nota = (
            "XGBoost no asigna un peso con signo. El número es la importancia: "
            "qué parte de las decisiones del modelo usa esa variable."
        )
    else:
        peso = _peso_conexiones(modelo.coefs_)
        nota = (
            "Peso de la red: suma de las conexiones desde esa variable hasta la predicción. "
            "Positivo sube el momento predicho."
        )
    participacion = 100.0 * np.abs(peso) / max(float(np.abs(peso).sum()), 1e-12)
    tabla = pd.DataFrame(
        {
            "Variable": [NOMBRES_VARIABLES.get(variable, variable) for variable in variables],
            "Peso": np.round(peso, 4),
            "Participación (%)": np.round(participacion, 1),
        }
    )
    return tabla.sort_values("Participación (%)", ascending=False).reset_index(drop=True), nota


def guardar_resultado(uuid_valor, df):
    os.makedirs(RUTA_RESULTADOS, exist_ok=True)
    ruta = os.path.join(RUTA_RESULTADOS, f"{uuid_valor}.csv")
    df.to_csv(ruta, index=False)
    return ruta


def cargar_resultado(uuid_valor):
    ruta = os.path.join(RUTA_RESULTADOS, f"{uuid_valor}.csv")
    if not os.path.isfile(ruta):
        return None
    return pd.read_csv(ruta)
