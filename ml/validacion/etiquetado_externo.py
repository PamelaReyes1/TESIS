"""15_etiquetado_externo: metadatos, independencia, grupos provisionales, catálogo HTML y características.

Nada de este módulo usa predicciones de los modelos: lo que genera sirve para etiquetar a ciegas.
"""
from __future__ import annotations

import html
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import comun as C
from . import transformaciones as T

DIR = C.SALIDA / "15_etiquetado_externo"
BD = DIR / "metadatos_bd"
TZ_ECUADOR = timezone(timedelta(hours=-5))
PAT_EPOCH = re.compile(r"(?:imagen|esp32)[-_](\d{13})")
PAT_UVA = re.compile(r"uva_(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})")


def _ts_nombre(nombre: str):
    m = PAT_EPOCH.search(nombre)
    if m:
        dt = datetime.fromtimestamp(int(m.group(1)) / 1000, tz=timezone.utc).astimezone(TZ_ECUADOR)
        return dt.replace(tzinfo=None), "epoch_ms_en_nombre (subida al servidor, hora Ecuador UTC-5)"
    m = PAT_UVA.search(nombre)
    if m:
        return datetime.strptime(f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}", "%Y-%m-%d %H:%M:%S"), "nombre_uva_(hora local)"
    return None, "desconocida"


def _hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


# ------------------------------------------------------------------ 1+2: manifiesto, BD, duplicados y grupos
def construir_manifiesto():
    DIR.mkdir(parents=True, exist_ok=True)
    me = pd.read_csv(C.carpeta(3) / "manifiesto_externo.csv")
    me["grupo"] = me.grupo_independencia.str[0]
    ts = me.image_path.map(lambda p: _ts_nombre(Path(p).name))
    me["fecha_hora_captura"] = [t[0] for t in ts]
    me["fuente_fecha_hora"] = [t[1] for t in ts]
    # --- BD (exportada en solo lectura)
    img = pd.read_csv(BD / "imagenes.csv", dtype={"id_medicion": "Int64"})
    med = pd.read_csv(BD / "mediciones.csv", parse_dates=["fecha_hora"])
    res_bd = C.leer_json(BD / "resumen_consulta_bd.json")
    por_sha = img.set_index("sha256")
    med = med.sort_values("fecha_hora")
    filas = []
    for _, r in me.iterrows():
        d = {"id_imagen_bd": None, "fecha_hora_bd": None, "id_medicion_bd": None, "temperatura_bd": None,
             "humedad_bd": None, "fecha_medicion_bd": None, "antiguedad_medicion_s": None,
             "estado_ambiental": None}
        if isinstance(r.sha256, str) and r.sha256 in por_sha.index:
            b = por_sha.loc[r.sha256]
            b = b.iloc[0] if isinstance(b, pd.DataFrame) else b
            d["id_imagen_bd"] = int(b.id_imagen); d["fecha_hora_bd"] = b.fecha_hora
            if pd.notna(b.id_medicion):
                m = med[med.id_medicion == int(b.id_medicion)]
                if len(m):
                    m = m.iloc[0]
                    age = (pd.Timestamp(b.fecha_hora) - m.fecha_hora).total_seconds()
                    d.update(id_medicion_bd=int(m.id_medicion), temperatura_bd=float(m.temperatura),
                             humedad_bd=float(m.humedad), fecha_medicion_bd=str(m.fecha_hora), antiguedad_medicion_s=age)
                    desfase = None
                    if r.fecha_hora_captura is not None and pd.notna(r.fecha_hora_captura):
                        desfase = abs((pd.Timestamp(b.fecha_hora) - pd.Timestamp(r.fecha_hora_captura)).total_seconds())
                    d["desfase_captura_vs_registro_bd_s"] = desfase
                    if desfase is not None and desfase > 7200:
                        # Foto antigua re-subida: la medición es del momento de la SUBIDA, no de la captura.
                        d["estado_ambiental"] = (f"NO_valida: medicion del momento de subida a la BD "
                                                 f"({desfase / 86400:.0f} días después de la captura)")
                    else:
                        d["estado_ambiental"] = ("real_sincronizada_<=60s" if 0 <= age <= 60 else
                                                 f"medicion_asociada_NO_sincronizada ({age:.0f} s)")
        if d["estado_ambiental"] is None:
            t = r.fecha_hora_captura
            if t is not None and pd.notna(t) and med.fecha_hora.min() <= pd.Timestamp(t) <= med.fecha_hora.max():
                prev = med[med.fecha_hora <= pd.Timestamp(t)].tail(1)
                if len(prev) and (pd.Timestamp(t) - prev.fecha_hora.iloc[0]).total_seconds() <= 60:
                    p = prev.iloc[0]
                    d.update(id_medicion_bd=int(p.id_medicion), temperatura_bd=float(p.temperatura),
                             humedad_bd=float(p.humedad), fecha_medicion_bd=str(p.fecha_hora),
                             antiguedad_medicion_s=(pd.Timestamp(t) - p.fecha_hora).total_seconds(),
                             estado_ambiental="candidata_por_hora (verificar zona horaria)")
                else:
                    d["estado_ambiental"] = "sin_medicion_en_±60s"
            else:
                d["estado_ambiental"] = (f"sin_medicion: la BD solo tiene mediciones entre "
                                         f"{res_bd['rango_mediciones']['a']} y {res_bd['rango_mediciones']['b']}")
        filas.append(d)
    me = pd.concat([me.reset_index(drop=True), pd.DataFrame(filas)], axis=1)
    # --- duplicados exactos y casi idénticos (pHash/dHash), entre externas
    val = me[me.tipo_entrada == "candidata"].copy()
    pares = []
    ids, ph, dh = val.image_id.tolist(), val.phash.tolist(), val.dhash.tolist()
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            hp = _hamming(ph[i], ph[j])
            if hp <= 12:
                pares.append({"a": ids[i], "b": ids[j], "hamming_phash": hp, "hamming_dhash": _hamming(dh[i], dh[j]),
                              "tipo": "exacto_sha256" if val.sha256.iloc[i] == val.sha256.iloc[j] else
                              ("casi_identico" if hp <= 6 else "parecido")})
    pares = pd.DataFrame(pares, columns=["a", "b", "hamming_phash", "hamming_dhash", "tipo"])
    pares.to_csv(DIR / "informe_duplicados_pares.csv", index=False, encoding="utf-8-sig")
    # --- grupos provisionales de racimo: componentes conexas de (pHash<=10) o (secuencia <=120 s y pHash<=18)
    padre = {i: i for i in ids}

    def raiz(x):
        while padre[x] != x:
            padre[x] = padre[padre[x]]; x = padre[x]
        return x
    for _, p in pares[pares.hamming_phash <= 10].iterrows():
        padre[raiz(p.a)] = raiz(p.b)
    v2 = val.dropna(subset=["fecha_hora_captura"]).sort_values("fecha_hora_captura")
    prev = None
    for _, r in v2.iterrows():
        if prev is not None and (r.fecha_hora_captura - prev.fecha_hora_captura).total_seconds() <= 120 \
                and r.grupo == prev.grupo and _hamming(r.phash, prev.phash) <= 18:
            padre[raiz(r.image_id)] = raiz(prev.image_id)
        prev = r
    comp = {i: raiz(i) for i in ids}
    orden = {c: f"PR{k + 1:03d}" for k, c in enumerate(dict.fromkeys(comp[i] for i in ids))}
    me["grupo_racimo_provisional"] = me.image_id.map(lambda i: orden.get(comp.get(i)) if i in comp else None)
    tam = me.groupby("grupo_racimo_provisional").image_id.transform("size")
    me["n_fotos_grupo_provisional"] = tam
    me["secuencia_temporal"] = None
    # --- secuencias: fotos a <=10 min de la anterior dentro de la misma fuente
    for g, s in me[me.fecha_hora_captura.notna()].sort_values("fecha_hora_captura").groupby("grupo"):
        k, ult = 0, None
        for idx, r in s.iterrows():
            if ult is None or (r.fecha_hora_captura - ult).total_seconds() > 600:
                k += 1
            me.loc[idx, "secuencia_temporal"] = f"{g}-SEQ{k:03d}"; ult = r.fecha_hora_captura
    me["coincide_con_dataset"] = me.sha256_en_dataset.notna() | (me.hamming_min_dataset <= 6)
    me["estado_independencia"] = np.where(
        me.grupo == "D", "relacionada_con_dataset (excluida)",
        np.where(me.duplicado_externo_de.notna(), "duplicado_exacto (excluido de métricas)",
                 np.where(me.tipo_entrada != "candidata", "entrada_invalida (OOD)",
                          "no_verificada: grupo de racimo provisional")))
    me.to_csv(DIR / "manifiesto_externo_ampliado.csv", index=False, encoding="utf-8-sig")
    # informe de duplicados
    resumen = {
        "archivos": int(len(me)), "por_grupo": me.groupby("grupo").size().to_dict(),
        "duplicados_exactos_externos": int(me.duplicado_externo_de.notna().sum()),
        "pares_casi_identicos_phash<=6": int((pares.hamming_phash <= 6).sum()),
        "fotos_coinciden_con_dataset": int(me.coincide_con_dataset.sum()),
        "grupos_racimo_provisionales_BC": int(me[me.grupo.isin(["B", "C"]) & (me.tipo_entrada == "candidata")
                                               & me.duplicado_externo_de.isna()].grupo_racimo_provisional.nunique()),
        "fotos_BC_evaluables": int((me.grupo.isin(["B", "C"]) & (me.tipo_entrada == "candidata")
                                    & me.duplicado_externo_de.isna()).sum()),
        "estado_ambiental": me.groupby("estado_ambiental").size().to_dict(),
        "fotos_en_bd": int(me.id_imagen_bd.notna().sum()),
        "advertencia": ("Los grupos de racimo son PROVISIONALES (similitud perceptual + proximidad temporal). "
                        "No demuestran independencia: dos grupos pueden ser el mismo racimo fotografiado "
                        "con otro ángulo. La identidad real del racimo solo la fija el etiquetado humano (bunch_id).")}
    C.a_json(resumen, DIR / "informe_duplicados_resumen.json")
    C.log(f"manifiesto ampliado: {resumen}")
    return me


# ------------------------------------------------------------------ características visuales (sesgo)
def _caracteristicas(rgb):
    h, w = rgb.shape[:2]
    f = 640 / max(h, w)
    peq = cv2.resize(rgb, (int(round(w * f)), int(round(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else rgb
    gris = cv2.cvtColor(peq, cv2.COLOR_RGB2GRAY); hsv = cv2.cvtColor(peq, cv2.COLOR_RGB2HSV)
    m, fr, est = T.mascara_grabcut(peq)
    borde = np.ones(gris.shape, bool); bh, bw = int(gris.shape[0] * .12), int(gris.shape[1] * .12)
    borde[bh:-bh, bw:-bw] = False
    yy, xx = np.where(m > 0)
    verde = ((hsv[..., 0] >= 20) & (hsv[..., 0] <= 45) & (hsv[..., 1] >= 50) & (hsv[..., 2] >= 40))
    return {"ancho": w, "alto": h, "megapixeles": w * h / 1e6, "relacion_aspecto": w / h,
            "brillo": float(gris.mean()), "contraste": float(gris.std()), "saturacion": float(hsv[..., 1].mean()),
            "tono_medio": float(hsv[..., 0].mean()), "r": float(peq[..., 0].mean()), "g": float(peq[..., 1].mean()),
            "b": float(peq[..., 2].mean()), "nitidez_laplaciano_640": float(cv2.Laplacian(gris, cv2.CV_64F).var()),
            "brillo_borde_fondo": float(gris[borde].mean()), "sat_borde_fondo": float(hsv[..., 1][borde].mean()),
            "frac_primer_plano_grabcut": fr, "estado_mascara": est,
            "frac_bbox_primer_plano": float((np.ptp(xx) + 1) * (np.ptp(yy) + 1) / m.size) if len(xx) else 0.0,
            "frac_pixeles_verde_uva": float(verde.mean()),
            "frac_subexpuesta": float((gris < 20).mean()), "frac_sobreexpuesta": float((gris > 235).mean())}


def caracteristicas(n_dataset_por_clase: int = 60):
    destino = DIR / "caracteristicas_visuales.csv"
    previo = pd.read_csv(destino) if destino.exists() else pd.DataFrame(columns=["image_id"])
    hechos = set(previo.image_id)
    me = pd.read_csv(DIR / "manifiesto_externo_ampliado.csv")
    me = me[(me.tipo_entrada == "candidata") & me.duplicado_externo_de.isna()]
    df, _, _ = C.datos_diagnosticos(con_imagenes=False)
    partes = []
    for c in C.CLASES:  # muestra repartida en el tiempo de cada sesión
        s = df[df.class_label == c].sort_values("capture_timestamp")
        partes.append(s.iloc[np.linspace(0, len(s) - 1, n_dataset_por_clase).astype(int)])
    ds = pd.concat(partes)
    tareas = [(r.image_id, r.image_path, f"externa_{r.grupo}") for _, r in me.iterrows()]
    tareas += [(r.image_id, r.image_path, f"dataset_{r.class_label}") for _, r in ds.iterrows()]
    filas = []
    for k, (iid, ruta, origen) in enumerate(tareas):
        if iid in hechos:
            continue
        try:
            filas.append({"image_id": iid, "origen": origen, **_caracteristicas(C.cargar_rgb(ruta))})
        except Exception as e:
            filas.append({"image_id": iid, "origen": origen, "error": str(e)[:100]})
        if len(filas) % 25 == 0:
            pd.concat([previo, pd.DataFrame(filas)]).to_csv(destino, index=False, encoding="utf-8-sig")
            C.log(f"características {k + 1}/{len(tareas)}")
    out = pd.concat([previo, pd.DataFrame(filas)])
    out.to_csv(destino, index=False, encoding="utf-8-sig")
    return out


# ------------------------------------------------------------------ catálogo HTML (sin predicciones)
def _miniatura(ruta: Path, destino: Path, lado=320):
    if destino.exists():
        return
    rgb = C.cargar_rgb(ruta); h, w = rgb.shape[:2]; f = lado / max(h, w)
    peq = cv2.resize(rgb, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    destino.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destino), cv2.cvtColor(peq, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def catalogo_html():
    me = pd.read_csv(DIR / "manifiesto_externo_ampliado.csv")
    mini = DIR / "miniaturas"
    for _, r in me.iterrows():
        try:
            _miniatura(Path(r.image_path), mini / f"{r.image_id}.jpg")
        except Exception:
            pass
    nombres = {"B": "B · Plataforma (independencia no verificable)", "C": "C · Pruebas históricas ya inspeccionadas",
               "D": "D · Relacionadas con el dataset (excluidas de métricas)"}
    partes = ["""<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Catálogo externo — etiquetado ciego</title>
<style>body{font-family:system-ui,Segoe UI,sans-serif;margin:20px;background:#fafafa;color:#222}
h2{border-bottom:2px solid #444;padding-bottom:4px;margin-top:36px}h3{margin:18px 0 6px;font-size:15px;color:#333}
.g{display:flex;flex-wrap:wrap;gap:10px}.c{background:#fff;border:1px solid #ccc;border-radius:6px;width:240px;padding:6px;font-size:11px}
.c img{width:100%;height:180px;object-fit:contain;background:#eee;cursor:zoom-in}.c b{font-size:11px}
.dup{border-color:#c33}.inv{opacity:.55}.meta{color:#555;line-height:1.35}#f{position:sticky;top:0;background:#fafafa;padding:8px 0}
.nota{background:#fff3cd;border:1px solid #e0c36b;padding:8px;border-radius:4px}</style></head><body>
<h1>Fotografías externas: catálogo para etiquetado ciego</h1>
<p class="nota">No se muestran predicciones ni probabilidades de los modelos. Los grupos de racimo son <b>provisionales</b>
(similitud perceptual y proximidad temporal) y no demuestran independencia. Clic en una imagen para abrir el original.</p>
<div id="f">Filtrar: <input id="q" placeholder="id, grupo, PR###, fecha..." oninput="filtra()" size="40"></div>"""]
    for g in ("B", "C", "D"):
        s = me[me.grupo == g]
        if not len(s):
            continue
        partes.append(f"<h2>{html.escape(nombres[g])} — {len(s)} archivos</h2>")
        for pr, t in s.groupby(s.grupo_racimo_provisional.fillna("sin_grupo"), sort=True):
            partes.append(f"<h3>Grupo provisional {html.escape(str(pr))} ({len(t)} fotos)</h3><div class='g'>")
            for _, r in t.sort_values("fecha_hora_captura").iterrows():
                cls = "c" + (" dup" if isinstance(r.duplicado_externo_de, str) else "") + (" inv" if r.tipo_entrada != "candidata" else "")
                orig = "file:///" + str(r.image_path).replace("/mnt/c/", "C:/")
                meta = [f"<b>{html.escape(r.image_id)}</b>", f"captura: {html.escape(str(r.fecha_hora_captura))}",
                        f"{r.ancho}×{r.alto}px · {r.dispositivo}", f"SHA {str(r.sha256)[:12]}",
                        f"pHash a dataset: {r.hamming_min_dataset} bits",
                        f"ambiente: {html.escape(str(r.estado_ambiental))}",
                        f"secuencia: {r.secuencia_temporal}"]
                if isinstance(r.duplicado_externo_de, str):
                    meta.append(f"<span style='color:#c33'>duplicado exacto de {html.escape(r.duplicado_externo_de)}</span>")
                if r.tipo_entrada != "candidata":
                    meta.append("entrada no válida (casi uniforme)")
                partes.append(f"<div class='{cls}' data-t='{html.escape(' '.join(map(str, [r.image_id, g, pr, r.fecha_hora_captura])))}'>"
                              f"<a href='{html.escape(orig)}' target='_blank'><img loading='lazy' src='miniaturas/{html.escape(r.image_id)}.jpg'></a>"
                              f"<div class='meta'>{'<br>'.join(meta)}</div></div>")
            partes.append("</div>")
    partes.append("""<script>function filtra(){const q=document.getElementById('q').value.toLowerCase();
document.querySelectorAll('.c').forEach(c=>c.style.display=c.dataset.t.toLowerCase().includes(q)?'':'none')}</script></body></html>""")
    (DIR / "catalogo_externo.html").write_text("\n".join(partes), encoding="utf-8")
    C.log("catálogo HTML listo")


def plantilla_etiquetas():
    me = pd.read_csv(DIR / "manifiesto_externo_ampliado.csv")
    ev = me[me.grupo.isin(["B", "C"]) & (me.tipo_entrada == "candidata") & me.duplicado_externo_de.isna()]
    ruta = DIR / "etiquetas_externas.csv"
    if ruta.exists():
        C.log("etiquetas_externas.csv ya existe: no se sobrescribe"); return
    ev[["image_id", "image_path", "grupo", "grupo_racimo_provisional"]].assign(
        etiqueta="", estado_etiqueta="", evaluador="", bunch_id="", posible_duplicado_de="",
        iluminacion="", soporte_fondo="", observaciones="", fecha_revision="").to_csv(
        ruta, index=False, encoding="utf-8-sig")
    (DIR / "PLANTILLA_etiquetas_externas.csv").write_text(ruta.read_text(encoding="utf-8-sig"), encoding="utf-8-sig")
