"""Encuentra y abre los Excel y CSV con los que ya trabaja KEPLER."""
import os
import zipfile

import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PADRE = os.path.dirname(RAIZ)
DATOS = os.path.join(RAIZ, "datos")

NOMBRE_EXCEL = "Informacion_Guitarra_TC_P0_Zublin_312.xlsx"
NOMBRE_CSV = "TC-P0_270219_070123.csv"


def _puntaje_columnas(columnas):
    texto = " ".join(str(columna).lower() for columna in columnas)
    claves = ("kg", "explosiv", "ucs", "young", "poisson", "puntaje", "largo", "disparo", "fecha")
    return sum(clave in texto for clave in claves)


def _rango_excel(nombre):
    bajo = nombre.lower()
    if bajo.endswith((".xlsx", ".xls")) and "informacion_guitarra" in bajo:
        return 0
    if "tronaduras" in bajo and "reproces" in bajo:
        return 1
    if "excel listo kepler" in bajo:
        return 2
    if "guitarra" in bajo and "procesado" not in bajo and bajo.endswith((".xlsx", ".xls")):
        return 3
    return 99


def _rango_csv(nombre):
    bajo = nombre.lower()
    if not bajo.endswith(".csv"):
        return 99
    if "tc-p0" in bajo or "tc_p0" in bajo:
        return 0
    return 99


def _extraer_conocidos():
    os.makedirs(DATOS, exist_ok=True)
    destino_excel = os.path.join(DATOS, NOMBRE_EXCEL)
    destino_csv = os.path.join(DATOS, NOMBRE_CSV)
    if os.path.isfile(destino_excel) and os.path.isfile(destino_csv):
        return
    candidatos = []
    for carpeta in (PADRE, RAIZ):
        if not os.path.isdir(carpeta):
            continue
        for nombre in os.listdir(carpeta):
            if nombre.lower().endswith(".zip"):
                candidatos.append(os.path.join(carpeta, nombre))
    for ruta_zip in candidatos:
        try:
            archivo = zipfile.ZipFile(ruta_zip)
        except zipfile.BadZipFile:
            continue
        with archivo:
            for miembro in archivo.namelist():
                base = os.path.basename(miembro)
                if not base or miembro.endswith("/"):
                    continue
                if not os.path.isfile(destino_excel) and _rango_excel(base) == 0:
                    with archivo.open(miembro) as origen, open(destino_excel, "wb") as salida:
                        salida.write(origen.read())
                if not os.path.isfile(destino_csv) and _rango_csv(base) == 0:
                    with archivo.open(miembro) as origen, open(destino_csv, "wb") as salida:
                        salida.write(origen.read())
        if os.path.isfile(destino_excel) and os.path.isfile(destino_csv):
            return


def _buscar(carpetas, rango):
    for carpeta in carpetas:
        if not os.path.isdir(carpeta):
            continue
        encontrados = []
        for nombre in os.listdir(carpeta):
            ruta = os.path.join(carpeta, nombre)
            if not os.path.isfile(ruta):
                continue
            orden = rango(nombre)
            if orden < 99:
                encontrados.append((orden, ruta))
        if encontrados:
            encontrados.sort(key=lambda item: (item[0], len(item[1])))
            return encontrados[0][1]
    return None


def buscar_defecto():
    _extraer_conocidos()
    excel = _buscar([DATOS, PADRE, RAIZ], _rango_excel)
    csv = _buscar([DATOS, PADRE, RAIZ], _rango_csv)
    return excel, csv


def guardar_subido(archivo, nombre):
    os.makedirs(DATOS, exist_ok=True)
    ruta = os.path.join(DATOS, nombre)
    datos = archivo.getvalue() if hasattr(archivo, "getvalue") else archivo.read()
    with open(ruta, "wb") as salida:
        salida.write(datos)
    return ruta


def leer_tabla(ruta):
    libro = pd.ExcelFile(ruta)
    mejor = None
    for hoja in libro.sheet_names:
        for encabezado in ([0, 1], 0):
            try:
                preview = pd.read_excel(libro, sheet_name=hoja, header=encabezado, nrows=0)
            except Exception:
                continue
            if len(preview.columns) == 0:
                continue
            puntaje = _puntaje_columnas(preview.columns)
            if "zublin" in str(hoja).lower():
                puntaje += 1
            if mejor is None or puntaje > mejor[0]:
                mejor = (puntaje, hoja, encabezado)
    if mejor is None or mejor[0] < 4:
        raise RuntimeError(f"No encontré la hoja de tronadura en {os.path.basename(ruta)}")
    _, hoja, encabezado = mejor
    tabla = pd.read_excel(libro, sheet_name=hoja, header=encabezado)
    if not isinstance(tabla.columns, pd.MultiIndex):
        tabla.columns = pd.MultiIndex.from_tuples([("", columna) for columna in tabla.columns])
    return tabla, hoja
