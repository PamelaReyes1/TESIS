"""Etapa 2: manifiesto multimodal (imagen + temperatura + humedad) trazable.

Reglas:
* Nunca se inventa ni imputa una medición. Sin lectura válida -> measurement_valid=False.
* Una lectura se acepta solo si es ANTERIOR a la foto (o posterior dentro de la
  tolerancia de reloj) y no más antigua que `tolerancia_medicion_s`.
* Las particiones del Excel anterior se ignoran: no corresponden a este protocolo.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .config import CLASE_A_INDICE, Config


def _desde_registro_xlsx(cfg: Config) -> pd.DataFrame:
    x = pd.read_excel(cfg.registro_ambiental_xlsx)
    reales = x[x["Origen"].astype(str).str.lower() == "real"].copy()
    if reales["Imagen"].duplicated().any():
        raise ValueError("El registro ambiental tiene nombres de foto repetidos")
    return pd.DataFrame({
        "image_name": reales["Imagen"].astype(str).str.lower(),
        "measurement_timestamp": pd.to_datetime(reales["Fecha medición original"], errors="coerce"),
        "registro_foto_timestamp": pd.to_datetime(reales["Fecha fotografía original"], errors="coerce"),
        "temperature_c": pd.to_numeric(reales["Temperatura (°C)"], errors="coerce"),
        "humidity_pct": pd.to_numeric(reales["Humedad (%)"], errors="coerce"),
        "estado_registro": reales["Estado de medición"].astype(str),
        "data_source": "registro_captura_xlsx",
    })


def _desde_bd(cfg: Config, capturas: pd.DataFrame) -> pd.DataFrame:
    """Asocia la última lectura de `mediciones` previa a cada foto (merge_asof hacia atrás)."""
    med = pd.read_csv(cfg.mediciones_bd_csv, parse_dates=["fecha_hora"]).sort_values("fecha_hora")
    cap = capturas[["image_name", "capture_timestamp"]].sort_values("capture_timestamp")
    tol = pd.Timedelta(seconds=cfg.tolerancia_reloj_s)
    cap = cap.assign(_t=cap.capture_timestamp + tol)
    j = pd.merge_asof(cap, med, left_on="_t", right_on="fecha_hora", direction="backward")
    return pd.DataFrame({
        "image_name": j.image_name, "measurement_id": j.id_medicion.astype("Int64").astype(str),
        "measurement_timestamp": j.fecha_hora, "temperature_c": j.temperatura,
        "humidity_pct": j.humedad, "estado_registro": "bd", "data_source": "mariadb_mediciones",
    })


def construir_manifiesto(cfg: Config) -> pd.DataFrame:
    cfg.dir_manifiesto.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(cfg.dir_auditoria / "inventario_imagenes.csv", parse_dates=["capture_timestamp"])
    base = inv[["image_id", "image_path", "class_label", "capture_timestamp", "fuente_timestamp",
                "session_id", "escena_id", "sha256"]].copy()
    base["image_name"] = base.image_path.map(lambda p: p.replace("\\", "/").split("/")[-1].lower())
    if cfg.mediciones_bd_csv and cfg.mediciones_bd_csv.exists():
        amb = _desde_bd(cfg, base)
    else:
        amb = _desde_registro_xlsx(cfg)
        amb["measurement_id"] = "xlsx:" + amb.measurement_timestamp.dt.strftime("%Y%m%dT%H%M%S.%f").fillna("na")
    m = base.merge(amb, on="image_name", how="left", validate="one_to_one")
    m["class_index"] = m.class_label.map(CLASE_A_INDICE).astype(int)
    m["original_image_id"] = m.image_id
    m["is_augmented"] = False
    m["sample_id"] = m.escena_id           # unidad provisional (colocación del racimo)
    m["bunch_id"] = ""                       # desconocido hasta anotación de control de calidad
    m["bunch_id_fuente"] = "no_disponible"
    m["measurement_delta_seconds"] = (m.capture_timestamp - m.measurement_timestamp).dt.total_seconds()
    if "registro_foto_timestamp" in m:
        m["desfase_nombre_vs_registro_s"] = (m.capture_timestamp - m.registro_foto_timestamp.dt.floor("s")).dt.total_seconds()
    t0, t1 = cfg.rango_temp_dht11
    h0, h1 = cfg.rango_hum_dht11
    motivos = []
    for r in m.itertuples():
        mot = []
        if pd.isna(r.temperature_c) or pd.isna(r.humidity_pct):
            mot.append("sin_medicion")
        else:
            if not (t0 <= r.temperature_c <= t1):
                mot.append("temperatura_fuera_rango_dht11")
            if not (h0 <= r.humidity_pct <= h1):
                mot.append("humedad_fuera_rango_dht11")
        if pd.isna(r.measurement_delta_seconds):
            mot.append("sin_marca_temporal_medicion")
        else:
            if r.measurement_delta_seconds < -cfg.tolerancia_reloj_s:
                mot.append("medicion_posterior_a_la_foto")
            if r.measurement_delta_seconds > cfg.tolerancia_medicion_s:
                mot.append("medicion_antigua")
        motivos.append(";".join(mot))
    m["motivo_invalidez"] = motivos
    m["measurement_valid"] = m.motivo_invalidez == ""
    # Anotaciones de control de calidad (opcionales, nunca sobrescriben la etiqueta).
    m["class_label_qc"] = ""
    if cfg.anotaciones_racimos_csv and cfg.anotaciones_racimos_csv.exists():
        an = pd.read_csv(cfg.anotaciones_racimos_csv, dtype=str).fillna("")
        an = an[["escena_id", "bunch_id", "lote_id", "etiqueta_revisada_qc"]]
        m = m.drop(columns=["bunch_id"]).merge(an, on="escena_id", how="left")
        m["bunch_id"] = m.bunch_id.fillna("")
        m["bunch_id_fuente"] = np.where(m.bunch_id != "", "anotacion_qc", "no_disponible")
        m["class_label_qc"] = m.etiqueta_revisada_qc.fillna("")
        m = m.drop(columns=["etiqueta_revisada_qc"])
    m["conflicto_etiqueta_qc"] = (m.class_label_qc != "") & (m.class_label_qc != m.class_label)
    columnas = ["image_id", "image_path", "original_image_id", "class_label", "class_index",
                "class_label_qc", "conflicto_etiqueta_qc", "sample_id", "bunch_id", "bunch_id_fuente",
                "session_id", "escena_id", "capture_timestamp", "fuente_timestamp",
                "measurement_id", "measurement_timestamp", "temperature_c", "humidity_pct",
                "measurement_delta_seconds", "measurement_valid", "motivo_invalidez",
                "is_augmented", "data_source", "sha256"]
    extra = [c for c in m.columns if c not in columnas and c not in ("image_name", "registro_foto_timestamp")]
    m = m[columnas + extra].sort_values("capture_timestamp").reset_index(drop=True)
    ruta = cfg.dir_manifiesto / "manifiesto_multimodal.csv"
    m.to_csv(ruta, index=False, encoding="utf-8-sig")
    huella = hashlib.sha256(ruta.read_bytes()).hexdigest()
    resumen = {
        "archivo": str(ruta), "sha256_manifiesto": huella, "n_imagenes": int(len(m)),
        "fuente_ambiental": m.data_source.dropna().unique().tolist(),
        "con_medicion_valida": int(m.measurement_valid.sum()),
        "sin_medicion_valida": int((~m.measurement_valid).sum()),
        "motivos_invalidez": m.loc[~m.measurement_valid, "motivo_invalidez"].value_counts().to_dict(),
        "delta_medicion_s": m.measurement_delta_seconds.describe().round(3).to_dict(),
        "lecturas_distintas": int(m.measurement_id.nunique()),
        "bunch_id_anotado": int((m.bunch_id != "").sum()),
        "conflictos_etiqueta_qc": int(m.conflicto_etiqueta_qc.sum()),
        "advertencia": ("measurement_id del registro xlsx es la marca temporal de la lectura; "
                        "no existe identificador de BD para estas fotos."),
    }
    (cfg.dir_manifiesto / "resumen_manifiesto.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False, default=str))
    return m
