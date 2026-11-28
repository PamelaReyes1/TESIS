"""Etapas sin TensorFlow: configuración, criterio congelado, inventario externo y protocolo piloto."""
from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import comun as C


def configuracion():
    out = C.carpeta(0)
    for n in C.CARPETAS:
        C.carpeta(n)
    df, meta, _ = C.datos_diagnosticos(con_imagenes=False)
    cfg = C.cfg_pipeline()
    conteos = df.groupby(["split", "class_label"]).size().unstack(fill_value=0)
    conteos.to_csv(out / "conteos_particion.csv", encoding="utf-8-sig")
    grupos = df.groupby("split").grupo_evaluacion.nunique().to_dict()
    gtest = (df[df.split == "test"].groupby(["grupo_evaluacion", "class_label"]).size()
             .reset_index(name="fotos"))
    gtest.to_csv(out / "grupos_test.csv", index=False, encoding="utf-8-sig")
    try:
        git = subprocess.check_output(["git", "-C", str(C.RAIZ_ML), "rev-parse", "HEAD"], text=True).strip()
        rama = subprocess.check_output(["git", "-C", str(C.RAIZ_ML), "branch", "--show-current"], text=True).strip()
    except Exception:
        git, rama = None, None
    d = {"fecha": datetime.now().isoformat(timespec="seconds"), "python": sys.version.split()[0],
         "plataforma": platform.platform(), "git_commit": git, "git_rama": rama,
         "serie": str(C.SERIE), "configuracion_serie": C.config_serie(),
         "modelos": {k: {"ruta": str(v), "sha256": C.sha256(v), "bytes": v.stat().st_size} for k, v in C.MODELOS.items()},
         "particion": {"archivo": str(cfg.dir_particiones / "particion_diagnostico_intra_sesion_seed42.csv"),
                       "sha256_verificado": meta["sha256_particion"],
                       "sha256_actual": C.sha256(cfg.dir_particiones / "particion_diagnostico_intra_sesion_seed42.csv"),
                       "manifiesto_sha256_verificado": meta["sha256_manifiesto"],
                       "manifiesto_sha256_actual": C.sha256(cfg.dir_manifiesto / "manifiesto_multimodal.csv"),
                       "estima_generalizacion": meta["estima_generalizacion_a_nuevas_capturas"],
                       "advertencia": meta["advertencia"]},
         "conteos": conteos.to_dict(), "grupos_por_split": grupos,
         "preprocesamiento": {"nombre": "letterbox_v1", "tam": cfg.tam, "segmentacion": cfg.segmentacion,
                              "fuente": "configuracion.json de la serie"},
         "dataset_original_intacto": "solo lectura; no se escribe en " + str(cfg.dataset_original)}
    C.a_json(d, out / "configuracion_validacion.json")
    t = conteos.loc["test"].to_dict()
    C.log(f"test: {t}  grupos test={grupos.get('test')}")
    return d


CRITERIO = {
    "fecha_congelacion": None,
    "naturaleza_del_test": "TEST DIAGNÓSTICO INTRA-SESIÓN (mismas sesiones, racimos e iluminación que train); "
                           "no es un test externo independiente",
    "regla_seleccion_provisional": [
        "1. F1 macro de VALIDACIÓN (regla del pipeline v3, fijada antes de entrenar)",
        "2. Desempate: log loss de validación, errores graves, ECE, latencia",
        "3. El multimodal solo se prefiere si la ablación en VALIDACIÓN muestra aporte ambiental "
        "(caída de F1 >= 0.02 al permutar T/H en >= 80 % de las semillas)",
        "4. Las métricas de test, robustez y fondo se INFORMAN; no cambian la selección ni ningún umbral",
    ],
    "errores_graves": ["Pudricion Alta -> Sano", "Pudricion leve -> Sano", "error con confianza > 0.90"],
    "ece_bins": 15, "bootstrap_iteraciones": 2000, "unidad_bootstrap": "grupo_evaluacion (bloque temporal)",
    "umbral_provisional_confianza": "se deriva SOLO de validación (cobertura-riesgo); no de test",
    "categorias_decision": {
        "A": "Modelo técnicamente funcional",
        "B": "Buen rendimiento diagnóstico, sin generalización externa demostrada",
        "C": "Validado para uso piloto bajo condiciones definidas (requiere pruebas externas independientes "
             "con etiquetas confiables)"},
    "prohibido": ["reentrenar", "modificar pesos", "elegir umbrales con test", "usar predicciones como etiquetas"],
}


def criterio():
    ruta = C.carpeta(0) / "criterio_congelado.json"
    if ruta.exists():
        C.log(f"El criterio ya estaba congelado ({C.sha256(ruta)[:12]}); no se modifica.")
        return C.leer_json(ruta)
    d = dict(CRITERIO, fecha_congelacion=datetime.now().isoformat(timespec="seconds"))
    C.a_json(d, ruta)
    C.log(f"Criterio congelado: {C.sha256(ruta)[:12]}")
    return d


# ------------------------------------------------------------------ inventario externo
FUENTES = [
    # (carpeta, grupo provisional, descripción)
    (C.TESIS / "tesisPamela-main/Modelos entrenados/Imagenes de prueba", "C",
     "Fotos de prueba históricas ya inspeccionadas con modelos anteriores"),
    (Path("/mnt/c/Users/ASUS/Pictures/Fotos_ESP32CAM"), "D?",
     "Capturas ESP32-CAM del 22/10/2026 06:33-06:42 (contiguas a la sesión de Pudrición Alta)"),
    (C.TESIS / "tesisPamela-main/telemetria-iot/Imagenes", "B",
     "Imágenes recibidas por la plataforma (subidas y ESP32), jul-oct 2026"),
]
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def inventario_externo():
    import cv2
    from uvas_ml.auditoria import dhash, phash
    out = C.carpeta(3)
    inv = pd.read_csv(C.cfg_pipeline().dir_auditoria / "inventario_imagenes.csv")
    sha_ds = dict(zip(inv.sha256, inv.image_id))
    ph_ds = np.array([int(h, 16) for h in inv.phash], dtype=np.uint64)
    t_ini = pd.to_datetime(inv.capture_timestamp).groupby(inv.class_label).agg(["min", "max"])
    filas = []
    for carpeta, grupo, desc in FUENTES:
        if not carpeta.exists():
            continue
        for p in sorted(carpeta.iterdir()):
            if p.suffix.lower() not in EXT:
                continue
            fila = {"image_id": f"{carpeta.name[:12].replace(' ', '_')}__{p.stem}", "image_path": str(p),
                    "fuente": desc, "url_origen": None, "licencia": "propia del proyecto (captura PIAGPRA/tesis)",
                    "clase_real": None, "estado_verificacion_etiqueta": "sin_etiqueta_verificada",
                    "evaluador": None, "bunch_id": None, "session_id": None,
                    "dispositivo": "ESP32-CAM" if ("esp32" in p.name.lower() or "ESP32" in str(carpeta)) else "desconocido",
                    "iluminacion": None, "temperature_c": None, "humidity_pct": None,
                    "procedencia_ambiental": "sin medición asociada", "fecha_adquisicion": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                    "usada_antes_para_seleccion": "si (inspección histórica)" if grupo == "C" else "no consta"}
            try:
                datos = p.read_bytes()
                rgb = C.cargar_rgb(p)
                gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                fila.update(ancho=rgb.shape[1], alto=rgb.shape[0], bytes=len(datos),
                            brillo=float(gris.mean()), contraste=float(gris.std()))
                import hashlib
                fila["sha256"] = hashlib.sha256(datos).hexdigest()
                ph, dh = phash(gris), dhash(gris)
                fila["phash"], fila["dhash"] = f"{ph:016x}", f"{dh:016x}"
                dist = np.array([bin(int(ph) ^ int(x)).count("1") for x in ph_ds])
                fila["hamming_min_dataset"] = int(dist.min())
                fila["imagen_dataset_mas_parecida"] = inv.image_id.iloc[int(dist.argmin())]
                fila["sha256_en_dataset"] = sha_ds.get(fila["sha256"])
                invalida = gris.std() < 4 or rgb.shape[0] < 64
                fila["tipo_entrada"] = "invalida_real" if invalida else "candidata"
            except Exception as e:
                fila.update(tipo_entrada="ilegible", observaciones=str(e)[:120])
            # independencia
            obs = []
            if fila.get("sha256_en_dataset"):
                g = "D"; obs.append("SHA-256 idéntico a una foto del dataset")
            elif fila.get("hamming_min_dataset", 99) <= 6:
                g = "D"; obs.append(f"casi idéntica (pHash a {fila['hamming_min_dataset']} bits) de {fila['imagen_dataset_mas_parecida']}")
            elif grupo == "D?":
                g = "D"; obs.append("misma cámara, montaje y racimo que la sesión de Pudrición Alta (minutos después)")
            elif grupo == "C":
                g = "C"
            else:
                g = "B"
            if fila.get("tipo_entrada") == "invalida_real":
                obs.append("imagen casi uniforme o diminuta: entrada no válida (se usa en OOD)")
            fila["grupo_independencia"] = {"A": "A_externa_independiente_verificada",
                                           "B": "B_independencia_no_verificable",
                                           "C": "C_prueba_historica_inspeccionada",
                                           "D": "D_relacionada_con_dataset"}[g]
            fila["observaciones"] = "; ".join(obs) or None
            filas.append(fila)
    me = pd.DataFrame(filas)
    # duplicados internos entre fuentes externas
    me["duplicado_externo_de"] = None
    vistos = {}
    for k, r in me.iterrows():
        if isinstance(r.get("sha256"), str):
            if r.sha256 in vistos:
                me.loc[k, "duplicado_externo_de"] = vistos[r.sha256]
            else:
                vistos[r.sha256] = r.image_id
    me.to_csv(out / "manifiesto_externo.csv", index=False, encoding="utf-8-sig")
    # plantilla ciega para etiquetado humano (sin predicciones)
    cand = me[(me.tipo_entrada == "candidata") & me.duplicado_externo_de.isna()]
    cand[["image_id", "image_path", "grupo_independencia"]].assign(
        clase_real="", seguridad_etiqueta_1a3="", evaluador="", fecha_revision="", bunch_id="",
        es_racimo_de_uva_si_no="", observaciones="").to_csv(
        out / "PLANTILLA_etiquetado_ciego.csv", index=False, encoding="utf-8-sig")
    _catalogo(cand, out)
    res = me.groupby(["grupo_independencia", "tipo_entrada"]).size().reset_index(name="n")
    res.to_csv(out / "resumen_inventario_externo.csv", index=False, encoding="utf-8-sig")
    C.a_json({"fuentes_revisadas": [str(f[0]) for f in FUENTES],
              "imagen_historica_imagen-1784689445183.jpg": "NO ENCONTRADA en C:/Users/ASUS (búsqueda recursiva por nombre)",
              "fotos_con_etiqueta_verificada": int(me.clase_real.notna().sum()),
              "resumen": res.to_dict(orient="records"),
              "fuentes_publicas": "no descargadas: requieren autorización explícita y verificación de licencia"},
             out / "resumen_busqueda_externa.json")
    C.log(f"inventario externo: {len(me)} archivos; {res.to_dict(orient='records')}")
    return me


def _catalogo(cand, out):
    plt = C.plt_tesis()
    cols, filas = 6, 5
    porpag = cols * filas
    for pag in range(int(np.ceil(len(cand) / porpag))):
        sub = cand.iloc[pag * porpag:(pag + 1) * porpag]
        fig, axs = plt.subplots(filas, cols, figsize=(15, 13))
        for ax in axs.ravel():
            ax.axis("off")
        for ax, (_, r) in zip(axs.ravel(), sub.iterrows()):
            try:
                ax.imshow(C.cargar_rgb(r.image_path))
            except Exception:
                pass
            ax.set_title(r.image_id[-28:], fontsize=7)
        fig.suptitle(f"Catálogo ciego para etiquetado (sin predicciones) — página {pag + 1}")
        C.guardar_fig(fig, out / "catalogo_ciego" / f"pagina_{pag + 1:02d}.png")


def protocolo_piloto():
    """Carpetas y plantillas para capturas nuevas (ESP32-CAM o teléfono) con clase registrada ANTES."""
    base = C.carpeta(3) / "ingreso_nuevas_fotos"
    for c in C.CLASES:
        (base / c.replace(" ", "_")).mkdir(parents=True, exist_ok=True)
    plantilla = base / "REGISTRO_PILOTO.csv"
    if not plantilla.exists():
        pd.DataFrame(columns=["image_file", "bunch_id", "clase_registrada_antes_de_inferir", "evaluador",
                              "fecha_hora_captura", "dispositivo", "angulo", "iluminacion", "fondo",
                              "temperature_c", "humidity_pct", "id_medicion_bd", "fecha_hora_medicion",
                              "procedencia_ambiental", "observaciones"]).to_csv(plantilla, index=False, encoding="utf-8-sig")
    (base / "LEEME_PROTOCOLO_PILOTO.md").write_text(PROTOCOLO, encoding="utf-8")
    C.log(f"protocolo piloto en {base}")


PROTOCOLO = """# Protocolo piloto de captura externa (objetivo inicial, no tamaño muestral formal)

1. **Antes de fotografiar**, un evaluador de calidad registra en `REGISTRO_PILOTO.csv`:
   `bunch_id` (etiqueta física en la bandeja), clase según el criterio de PIAGPRA y su nombre.
   La clase no se cambia después de ver la predicción.
2. Objetivo: >= 10 racimos independientes por clase (Sano, Pudricion leve, Pudricion Alta),
   5 fotos por racimo (ángulos 0°, 90°, 180°, 270° y cenital).
3. **Intercalar las clases** (S, L, A, S, L, A...) en la misma sesión, para que hora e iluminación
   no coincidan con la clase. Repetir en al menos 2 días y con 2 iluminaciones (lámpara encendida/apagada).
4. Variar el fondo (bandeja, mesa, cartón) por igual en todas las clases.
5. Cámaras: ESP32-CAM desde el botón «Tomar foto» de la app (queda la medición en MariaDB) y un teléfono.
6. Temperatura y humedad: anotar `id_medicion_bd` y su hora; si la medición tiene más de 60 s respecto
   a la foto, dejar T/H vacías (no se imputan).
7. Guardar las fotos en `ingreso_nuevas_fotos/<clase>/` con nombre `<bunch_id>_<n>.jpg`.
8. Evaluar con `herramienta_manual.analizar_carpeta(...)` y después `metricas_piloto(...)`:
   los intervalos de confianza se calculan remuestreando **racimos**, no fotos.
"""
