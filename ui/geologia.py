"""Zonas geológicas del túnel a partir de las columnas reales del Excel."""
import re

import numpy as np
import pandas as pd

# Colores claros para que los puntos de los modelos sigan leyéndose.
COLORES_ZONA = [
    "rgba(70, 130, 180, 0.16)",
    "rgba(218, 165, 32, 0.18)",
    "rgba(60, 150, 90, 0.16)",
    "rgba(140, 100, 180, 0.16)",
    "rgba(200, 90, 70, 0.14)",
    "rgba(90, 90, 90, 0.12)",
]
COLOR_SIN_DATO = "rgba(120, 120, 120, 0.10)"


def _buscar_columna(columnas, patrones, excluir=()):
    for patron in patrones:
        for columna in columnas:
            nombre = str(columna).lower()
            if any(txt in nombre for txt in excluir):
                continue
            if re.search(patron, nombre):
                return columna
    return None


def _texto(valor):
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return None
    texto = str(valor).strip()
    if not texto or texto.lower() in {"nan", "none", "-", "nat"}:
        return None
    return texto


def _gsi_extremos(textos):
    numeros = []
    for texto in textos:
        limpio = _texto(texto)
        if not limpio:
            continue
        numeros.extend(int(n) for n in re.findall(r"\d+", limpio))
    if not numeros:
        return None, None
    return min(numeros), max(numeros)


def _mas_frecuente(serie):
    valores = [_texto(v) for v in serie]
    valores = [v for v in valores if v]
    if not valores:
        return None
    return pd.Series(valores).mode().iloc[0]


def extraer(df):
    """Arma una tabla por disparo con PK y las variables geológicas que existan."""
    columnas = list(df.columns)
    col_disparo = _buscar_columna(
        columnas,
        [r"n_disparo", r"disparo"],
        excluir=("kg", "diagrama"),
    )
    if col_disparo is None:
        return pd.DataFrame()

    col_pk = _buscar_columna(columnas, [r"^pk$", r"(^|_)pk(_|$)"])
    col_ucs = _buscar_columna(columnas, [r"ucs"])
    col_young = _buscar_columna(columnas, [r"young"])
    col_poisson = _buscar_columna(columnas, [r"poisson"])
    col_gsi = _buscar_columna(columnas, [r"gsi_puntaje", r"puntaje", r"gsi"])
    col_lito = _buscar_columna(columnas, [r"litolog"])
    col_bloc = _buscar_columna(columnas, [r"blocosidad"])
    col_cond = _buscar_columna(columnas, [r"condicion_estructuras", r"gsi_condicion"])
    col_agua = _buscar_columna(columnas, [r"condicion_de_agua", r"agua"])

    tabla = pd.DataFrame({
        "n_disparo": pd.to_numeric(df[col_disparo], errors="coerce"),
    })
    if col_pk is not None:
        tabla["pk"] = pd.to_numeric(df[col_pk], errors="coerce")
    if col_ucs is not None:
        tabla["ucs_mpa"] = pd.to_numeric(df[col_ucs], errors="coerce")
    if col_young is not None:
        tabla["modulo_de_young_gpa"] = pd.to_numeric(df[col_young], errors="coerce")
    if col_poisson is not None:
        tabla["razon_poisson"] = pd.to_numeric(df[col_poisson], errors="coerce")
    if col_gsi is not None:
        tabla["gsi"] = df[col_gsi].map(_texto)
    if col_lito is not None:
        tabla["litologia"] = df[col_lito].map(_texto)
    if col_bloc is not None:
        tabla["gsi_blocosidad"] = df[col_bloc].map(_texto)
    if col_cond is not None:
        tabla["gsi_condicion"] = df[col_cond].map(_texto)
    if col_agua is not None:
        tabla["condicion_agua"] = df[col_agua].map(_texto)

    tabla = tabla.dropna(subset=["n_disparo"]).sort_values("n_disparo")
    tabla = tabla.drop_duplicates("n_disparo", keep="first").reset_index(drop=True)
    return tabla


def _clave_zona(fila):
    ucs = fila["ucs_mpa"] if "ucs_mpa" in fila and pd.notna(fila["ucs_mpa"]) else None
    young = (
        fila["modulo_de_young_gpa"]
        if "modulo_de_young_gpa" in fila and pd.notna(fila["modulo_de_young_gpa"])
        else None
    )
    if ucs is None and young is None:
        return ("sin_dato", None, None)
    return ("geologia", None if ucs is None else float(ucs), None if young is None else float(young))


def _etiqueta(clave, indice):
    tipo, ucs, young = clave
    if tipo == "sin_dato":
        return "Sin UCS/Young"
    partes = []
    if ucs is not None:
        partes.append(f"UCS {ucs:g} MPa")
    if young is not None:
        partes.append(f"Young {young:g} GPa")
    return f"Zona {indice}: " + ", ".join(partes)


def construir_zonas(geo):
    """Corta el túnel cuando cambian UCS o el módulo de Young."""
    if geo is None or geo.empty or "n_disparo" not in geo.columns:
        return []
    if "ucs_mpa" not in geo.columns and "modulo_de_young_gpa" not in geo.columns:
        return []

    trabajo = geo.sort_values("n_disparo").reset_index(drop=True)
    claves = [_clave_zona(fila) for _, fila in trabajo.iterrows()]
    zonas = []
    inicio = 0
    color_por_clave = {}
    siguiente_color = 0
    indice_geo = 0

    def cerrar(fin):
        nonlocal siguiente_color, indice_geo
        tramo = trabajo.iloc[inicio:fin]
        clave = claves[inicio]
        if clave[0] == "sin_dato":
            color = COLOR_SIN_DATO
            nombre = "Sin UCS/Young"
            codigo = "SD"
        elif clave[1] is None or clave[2] is None:
            color = COLOR_SIN_DATO
            codigo = "SP"
            partes = []
            if clave[1] is not None:
                partes.append(f"UCS {clave[1]:g} MPa")
            if clave[2] is not None:
                partes.append(f"Young {clave[2]:g} GPa")
            nombre = "Dato parcial: " + ", ".join(partes)
        else:
            if clave not in color_por_clave:
                color_por_clave[clave] = COLORES_ZONA[siguiente_color % (len(COLORES_ZONA) - 1)]
                siguiente_color += 1
                indice_geo += 1
                color_por_clave[(clave, "indice")] = indice_geo
            color = color_por_clave[clave]
            codigo = f"G{color_por_clave[(clave, 'indice')]}"
            nombre = _etiqueta(clave, color_por_clave[(clave, "indice")])
        gsi_min, gsi_max = _gsi_extremos(tramo["gsi"]) if "gsi" in tramo.columns else (None, None)
        poisson_vals = []
        if "razon_poisson" in tramo.columns:
            poisson_vals = sorted({float(v) for v in tramo["razon_poisson"].dropna().unique()})
        zona = {
            "codigo": codigo,
            "nombre": nombre,
            "clave": clave,
            "color": color,
            "n_inicio": float(tramo["n_disparo"].iloc[0]),
            "n_fin": float(tramo["n_disparo"].iloc[-1]),
            "disparos": int(len(tramo)),
            "pk_inicio": float(tramo["pk"].iloc[0]) if "pk" in tramo.columns and pd.notna(tramo["pk"].iloc[0]) else None,
            "pk_fin": float(tramo["pk"].iloc[-1]) if "pk" in tramo.columns and pd.notna(tramo["pk"].iloc[-1]) else None,
            "ucs_mpa": clave[1],
            "young_gpa": clave[2],
            "poisson": poisson_vals,
            "gsi_min": gsi_min,
            "gsi_max": gsi_max,
            "gsi_frecuente": _mas_frecuente(tramo["gsi"]) if "gsi" in tramo.columns else None,
            "litologia": _mas_frecuente(tramo["litologia"]) if "litologia" in tramo.columns else None,
            "blocosidad": _mas_frecuente(tramo["gsi_blocosidad"]) if "gsi_blocosidad" in tramo.columns else None,
            "condicion_gsi": _mas_frecuente(tramo["gsi_condicion"]) if "gsi_condicion" in tramo.columns else None,
            "agua": _mas_frecuente(tramo["condicion_agua"]) if "condicion_agua" in tramo.columns else None,
        }
        zonas.append(zona)

    for i in range(1, len(trabajo)):
        if claves[i] != claves[i - 1]:
            cerrar(i)
            inicio = i
    cerrar(len(trabajo))
    return zonas


def tabla_zonas(zonas):
    filas = []
    for zona in zonas:
        poisson = ", ".join(f"{v:g}" for v in zona["poisson"]) if zona["poisson"] else "—"
        if zona["gsi_min"] is None:
            gsi = "—"
        elif zona["gsi_frecuente"]:
            gsi = f"{zona['gsi_min']}–{zona['gsi_max']} (más frecuente {zona['gsi_frecuente']})"
        else:
            gsi = f"{zona['gsi_min']}–{zona['gsi_max']}"
        pk = "—"
        if zona["pk_inicio"] is not None and zona["pk_fin"] is not None:
            pk = f"{zona['pk_inicio']:.1f} – {zona['pk_fin']:.1f}"
        filas.append({
            "Zona": zona["codigo"],
            "Disparos": f"{zona['n_inicio']:.0f}–{zona['n_fin']:.0f}",
            "PK (m)": pk,
            "UCS (MPa)": "—" if zona["ucs_mpa"] is None else f"{zona['ucs_mpa']:g}",
            "Young (GPa)": "—" if zona["young_gpa"] is None else f"{zona['young_gpa']:g}",
            "Poisson": poisson,
            "GSI": gsi,
            "Litología": zona["litologia"] or "—",
            "Blocosidad": zona["blocosidad"] or "—",
            "Condición estructuras": zona["condicion_gsi"] or "—",
            "Agua": zona["agua"] or "—",
            "N° disparos": zona["disparos"],
        })
    return pd.DataFrame(filas)


def aplicar_fondo(fig, geo, zonas):
    """Pinta franjas de fondo y deja el PK visible junto al número de disparo."""
    if not zonas:
        return fig

    for zona in zonas:
        fig.add_vrect(
            x0=zona["n_inicio"] - 0.5,
            x1=zona["n_fin"] + 0.5,
            fillcolor=zona["color"],
            opacity=1.0,
            layer="below",
            line_width=0,
        )
        ancho = zona["n_fin"] - zona["n_inicio"]
        if zona["codigo"].startswith("G") and ancho >= 20 and zona["ucs_mpa"] is not None:
            fig.add_annotation(
                x=(zona["n_inicio"] + zona["n_fin"]) / 2.0,
                y=1.02,
                yref="paper",
                text=f"{zona['codigo']} · UCS {zona['ucs_mpa']:g}",
                showarrow=False,
                yanchor="bottom",
                font=dict(size=12, color="#333333"),
            )

    for zona in zonas[1:]:
        fig.add_vline(
            x=zona["n_inicio"] - 0.5,
            line_width=1,
            line_dash="dot",
            line_color="rgba(80,80,80,0.45)",
        )

    if geo is not None and not geo.empty and "pk" in geo.columns and geo["pk"].notna().any():
        pares = geo.dropna(subset=["n_disparo", "pk"]).sort_values("n_disparo")
        if len(pares) >= 2:
            cantidad = min(8, len(pares))
            indices = np.linspace(0, len(pares) - 1, cantidad).round().astype(int)
            muestra = pares.iloc[sorted(set(indices))]
            fig.update_xaxes(
                tickmode="array",
                tickvals=muestra["n_disparo"].tolist(),
                ticktext=[
                    f"{int(n)}<br>PK {pk:.0f}"
                    for n, pk in zip(muestra["n_disparo"], muestra["pk"])
                ],
                title_text="N° Disparo y PK (m)",
            )
        else:
            fig.update_xaxes(title_text="N° Disparo y PK (m)")
    return fig


def hover_geologia(geo, disparos):
    """Texto de hover con PK y geología para cada disparo, sin inventar valores."""
    if geo is None or geo.empty:
        return None
    mapa = geo.set_index("n_disparo")
    textos = []
    for disparo in disparos:
        clave = float(disparo) if pd.notna(disparo) else None
        if clave is None or clave not in mapa.index:
            textos.append("Sin geología para este disparo")
            continue
        fila = mapa.loc[clave]
        if isinstance(fila, pd.DataFrame):
            fila = fila.iloc[0]
        partes = [f"Disparo {int(clave)}"]
        if "pk" in fila and pd.notna(fila["pk"]):
            partes.append(f"PK {float(fila['pk']):.1f} m")
        if "ucs_mpa" in fila and pd.notna(fila["ucs_mpa"]):
            partes.append(f"UCS {float(fila['ucs_mpa']):g} MPa")
        if "modulo_de_young_gpa" in fila and pd.notna(fila["modulo_de_young_gpa"]):
            partes.append(f"Young {float(fila['modulo_de_young_gpa']):g} GPa")
        if "razon_poisson" in fila and pd.notna(fila["razon_poisson"]):
            partes.append(f"Poisson {float(fila['razon_poisson']):g}")
        if "gsi" in fila and pd.notna(fila["gsi"]) and fila["gsi"]:
            partes.append(f"GSI {fila['gsi']}")
        if "litologia" in fila and pd.notna(fila["litologia"]) and fila["litologia"]:
            partes.append(f"Litología {fila['litologia']}")
        textos.append("<br>".join(partes))
    return textos
