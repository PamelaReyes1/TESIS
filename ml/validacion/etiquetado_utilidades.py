"""Utilidades para el etiquetado ciego de las 318 fotos externas (B = plataforma, C = históricas).

Ninguna función muestra ni lee predicciones de los modelos. El grupo D (19 fotos casi idénticas a la
sesión de Pudrición Alta) no está en el archivo de etiquetas y nunca se evalúa con B ni con C.

    from validacion import etiquetado_utilidades as EU
    EU.progreso()                 # tabla de avance por grupo, etiqueta y estado
    EU.exportar()                 # copia con fecha (CSV + Excel), separada por grupo
    EU.revisar_repetidos()        # posibles racimos repetidos (miniaturas, sin predicciones)
    EU.coherencia_bunch_id()      # bunch_id con etiquetas contradictorias o compartido entre grupos
"""
from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import comun as C

DIR = C.SALIDA / "15_etiquetado_externo"
CSV = DIR / "etiquetas_externas.csv"
CLASES_VALIDAS = ["Sano", "Pudricion leve", "Pudricion Alta"]
NO_CLASE = ["Dudoso", "No contiene uvas", "Calidad insuficiente"]


def _leer(ruta=None) -> pd.DataFrame:
    df = pd.read_csv(ruta or CSV, dtype=str, keep_default_na=False)
    if "D" in set(df.grupo):
        raise RuntimeError("El archivo de etiquetas contiene fotos del grupo D: no deben mezclarse con B y C")
    return df


def progreso(ruta=None) -> pd.DataFrame:
    """Avance del etiquetado por grupo (B y C por separado)."""
    df = _leer(ruta)
    filas = []
    for g, d in df.groupby("grupo"):
        et = d[d.etiqueta != ""]
        filas.append({
            "grupo": g, "fotos": len(d), "etiquetadas": len(et), "pendientes": int((d.etiqueta == "").sum()),
            "avance_pct": round(100 * len(et) / len(d), 1),
            "verificadas_QC": int((et.estado_etiqueta == "verificada_QC").sum()),
            "provisionales": int((et.estado_etiqueta == "provisional").sum()),
            **{f"n_{c}": int((et.etiqueta == c).sum()) for c in CLASES_VALIDAS + NO_CLASE},
            "con_bunch_id": int((d.bunch_id != "").sum()),
            "racimos_bunch_id": int(d.loc[d.bunch_id != "", "bunch_id"].nunique()),
            "evaluadores": ", ".join(sorted(set(et.evaluador) - {""})),
        })
    t = pd.DataFrame(filas).set_index("grupo")
    print("Las métricas externas usan por defecto solo etiquetas verificada_QC; las provisionales se informan aparte.")
    return t


def exportar(destino: Path | None = None, ruta=None) -> dict:
    """Copia de seguridad fechada de las etiquetas (no modifica el archivo de trabajo).
    Genera un CSV completo y un Excel con una hoja por grupo y una de resumen."""
    df = _leer(ruta)
    sello = datetime.now().strftime("%Y%m%d_%H%M%S")
    destino = Path(destino or DIR / "exportaciones")
    destino.mkdir(parents=True, exist_ok=True)
    csv = destino / f"etiquetas_externas_{sello}.csv"
    df.to_csv(csv, index=False, encoding="utf-8-sig")
    xlsx = destino / f"etiquetas_externas_{sello}.xlsx"
    with pd.ExcelWriter(xlsx) as xw:
        progreso(ruta).to_excel(xw, sheet_name="progreso")
        for g, d in df.groupby("grupo"):
            d.drop(columns=["image_path"]).to_excel(xw, sheet_name=f"grupo_{g}", index=False)
    print(f"Exportado: {csv.name} y {xlsx.name} en {destino}")
    return {"csv": csv, "xlsx": xlsx}


def _miniatura_b64(ruta: str, lado: int = 180) -> str:
    import cv2
    rgb = C.cargar_rgb(ruta); h, w = rgb.shape[:2]; f = lado / max(h, w)
    peq = cv2.resize(rgb, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(peq, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode()


def tabla_repetidos(ruta=None, umbral_phash: int = 6) -> pd.DataFrame:
    """Pares de fotos B/C posiblemente del mismo racimo, según el informe de duplicados
    (pHash <= umbral) y los grupos provisionales. Incluye la etiqueta humana de cada foto si ya existe."""
    df = _leer(ruta).set_index("image_id")
    pares = pd.read_csv(DIR / "informe_duplicados_pares.csv", dtype=str, keep_default_na=False)
    a, b = "a", "b"   # columnas: a, b, hamming_phash, hamming_dhash, tipo
    p = pares[pares[a].isin(df.index) & pares[b].isin(df.index)].copy()
    p = p[pd.to_numeric(p.hamming_phash, errors="coerce") <= umbral_phash]
    for lado, c in (("a", a), ("b", b)):
        p[f"etiqueta_{lado}"] = p[c].map(df.etiqueta)
        p[f"bunch_id_{lado}"] = p[c].map(df.bunch_id)
        p[f"grupo_prov_{lado}"] = p[c].map(df.grupo_racimo_provisional)
    p["conflicto_etiqueta"] = (p.etiqueta_a != "") & (p.etiqueta_b != "") & (p.etiqueta_a != p.etiqueta_b)
    p["bunch_id_distinto"] = (p.bunch_id_a != "") & (p.bunch_id_b != "") & (p.bunch_id_a != p.bunch_id_b)
    return p.rename(columns={a: "foto_a", b: "foto_b"}).reset_index(drop=True)


def revisar_repetidos(grupo_provisional: str | None = None, max_grupos: int = 15, ruta=None):
    """Muestra en Jupyter las fotos de cada grupo de racimo provisional con más de una foto, para que
    la persona decida si son el mismo racimo físico (y escriba el mismo bunch_id en el etiquetador).
    No muestra predicciones."""
    from IPython.display import HTML, display
    df = _leer(ruta)
    grupos = df.groupby("grupo_racimo_provisional")
    sel = [g for g, d in grupos if len(d) > 1]
    if grupo_provisional:
        sel = [grupo_provisional]
    partes = []
    for g in sel[:max_grupos]:
        d = df[df.grupo_racimo_provisional == g]
        celdas = "".join(
            f"<div style='display:inline-block;margin:3px;text-align:center;font-size:10px;width:186px'>"
            f"<img src='data:image/jpeg;base64,{_miniatura_b64(r.image_path)}'><br>{r.image_id[-22:]}"
            f"<br>etiqueta: {r.etiqueta or '—'} · bunch_id: {r.bunch_id or '—'}</div>" for r in d.itertuples())
        partes.append(f"<h4 style='margin:8px 0 2px'>{g} · grupo {d.grupo.iloc[0]} · {len(d)} fotos</h4>{celdas}")
    print(f"Grupos provisionales con más de una foto: {len(sel)} (mostrando {min(len(sel), max_grupos)}). "
          "Use max_grupos o grupo_provisional='PR012' para ver otros.")
    display(HTML("".join(partes)))
    return sel


def coherencia_bunch_id(ruta=None) -> dict:
    """Problemas de coherencia que conviene corregir antes de evaluar."""
    df = _leer(ruta)
    con = df[df.bunch_id != ""]
    et = con[con.etiqueta.isin(CLASES_VALIDAS)]
    etiquetas_por_bunch = et.groupby("bunch_id").etiqueta.nunique()
    grupos_por_bunch = con.groupby("bunch_id").grupo.nunique()
    r = {
        "bunch_id_con_etiquetas_distintas": et[et.bunch_id.isin(etiquetas_por_bunch[etiquetas_por_bunch > 1].index)]
            [["bunch_id", "image_id", "etiqueta", "estado_etiqueta"]].sort_values("bunch_id"),
        "bunch_id_en_B_y_C_a_la_vez": sorted(grupos_por_bunch[grupos_por_bunch > 1].index),
        "etiquetadas_sin_bunch_id": int(((df.etiqueta != "") & (df.bunch_id == "")).sum()),
        "pares_casi_identicos_con_conflicto": tabla_repetidos(ruta).query("conflicto_etiqueta"),
    }
    print(f"bunch_id con etiquetas distintas: {r['bunch_id_con_etiquetas_distintas'].bunch_id.nunique()} · "
          f"bunch_id en B y C: {len(r['bunch_id_en_B_y_C_a_la_vez'])} · etiquetadas sin bunch_id: {r['etiquetadas_sin_bunch_id']} · "
          f"pares casi idénticos con etiqueta distinta: {len(r['pares_casi_identicos_con_conflicto'])}")
    print("Nota: un mismo racimo puede cambiar de clase con el tiempo; una contradicción no es necesariamente un error, "
          "pero debe revisarse y explicarse en observaciones.")
    return r
