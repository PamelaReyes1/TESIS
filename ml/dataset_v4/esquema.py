"""Esquema de los registros del dataset v4 (columnas, valores admitidos y validación)."""
from __future__ import annotations

import re

import pandas as pd

CLASES = ["Sano", "Pudricion leve", "Pudricion Alta"]
ETIQUETAS_NO_CLASE = ["Dudoso", "No contiene uvas", "Calidad insuficiente"]
ESTADOS_VERIFICACION = ["provisional", "verificada_QC", "en_disputa", "descartada"]
CAMARAS = ["ESP32-CAM_OV2640", "movil", "camara_externa"]
ILUMINACION = ["natural_difusa", "natural_directa", "fluorescente", "led_blanca", "mixta", "baja"]
SOPORTES = ["bandeja_gris_estandar", "mesa_linea_empaque", "caja_carton", "mano_con_guante", "malla_plastica",
            "mesa_madera", "superficie_oscura", "otro"]
# madera y oscuro: condiciones de las sesiones v3 (Alta/leve sobre madera, Sano en escena oscura). En v4 se usan
# en la MISMA proporción para las tres clases, para romper la asociación fondo-clase hallada en la Fase 1.
FONDOS = ["neutro_gris", "linea_empaque", "cajas", "madera", "oscuro", "mixto", "otro"]
ANGULOS = ["superior_90", "oblicuo_45", "lateral_0"]
LESION_VISIBLE = ["si", "no", "dudoso", ""]   # ¿se ve en ESTA foto el signo que justifica la clase del racimo?
# fondo_vacio: el fondo sin uvas (banco de fondos para aumento y para pruebas de fondo intercambiado).
# referencia_color: tarjeta gris/blanca bajo la luz de la sesión (control de iluminación; nunca entra al dataset).
# detalle_lesion: primer plano del signo de pudrición, para QC y para anotar máscaras de lesión (no entra al dataset).
TIPOS_FOTO = ["dataset", "identificacion", "sincronizacion_reloj", "control_vacio", "fondo_vacio",
              "referencia_color", "detalle_lesion"]
FUENTES_TIMESTAMP = ["exif", "nombre_archivo", "manual", "servidor_bd", "fecha_modificacion_no_confiable"]

PATRON_ID = {
    "session_id": re.compile(r"^S4-\d{3}$"),          # S4-001
    "bunch_id": re.compile(r"^R4-\d{4}$"),            # R4-0001
    "image_id": re.compile(r"^S4-\d{3}_R4-\d{4}_\d{2}$"),
}

COLUMNAS_CAPTURAS = [
    "image_id", "bunch_id", "session_id", "tipo_foto", "orden_en_sesion", "clase_real", "estado_verificacion",
    "etiquetador", "fecha_etiqueta", "revisor_qc", "fecha_revision_qc", "fecha_hora_captura", "fuente_timestamp",
    "camara", "resolucion", "temperature_c", "humidity_pct", "measurement_id", "measurement_timestamp",
    "desfase_medicion_s", "medicion_valida", "iluminacion", "soporte", "fondo", "distancia_cm", "angulo",
    "cara_racimo", "lesion_visible", "observaciones", "archivo_original", "ruta_conservada", "sha256", "bytes", "fecha_registro",
    "registrado_por",
]
COLUMNAS_RACIMOS = [
    "bunch_id", "session_id", "clase_real", "estado_verificacion", "variedad", "origen_lote", "fecha_cosecha",
    "dias_desde_cosecha", "descripcion_signos", "danio_mecanico", "deshidratacion", "etiquetador", "revisor_qc",
    "segunda_opinion", "acuerdo_revisores", "observaciones",
]
COLUMNAS_SESIONES = [
    "session_id", "fecha", "hora_inicio", "hora_fin", "lugar", "responsable", "camara", "iluminacion",
    "soporte_principal", "fondos_usados", "sensor_ambiental", "reloj_sincronizado", "foto_sincronizacion",
    "n_racimos_sano", "n_racimos_leve", "n_racimos_alta", "particion_asignada", "observaciones",
]


def validar_capturas(df: pd.DataFrame) -> list[str]:
    """Devuelve una lista de problemas. Lista vacía = sin problemas de formato."""
    p = []
    faltan = [c for c in COLUMNAS_CAPTURAS if c not in df]
    if faltan:
        p.append(f"faltan columnas: {faltan}")
        return p
    for col, opciones in (("clase_real", CLASES + ETIQUETAS_NO_CLASE + [""]),
                          ("estado_verificacion", ESTADOS_VERIFICACION), ("camara", CAMARAS),
                          ("iluminacion", ILUMINACION + [""]), ("soporte", SOPORTES + [""]),
                          ("fondo", FONDOS + [""]), ("angulo", ANGULOS + [""]), ("tipo_foto", TIPOS_FOTO),
                          ("lesion_visible", LESION_VISIBLE)):
        malos = sorted(set(df[col].fillna("").astype(str)) - set(opciones))
        if malos:
            p.append(f"{col}: valores no admitidos {malos[:5]}")
    for col in ("session_id", "bunch_id", "image_id"):
        s = df[col].fillna("").astype(str)
        malos = s[~s.str.match(PATRON_ID[col])]
        if len(malos):
            p.append(f"{col}: {len(malos)} identificadores con formato incorrecto (p. ej. {malos.iloc[0]!r})")
    if df.image_id.duplicated().any():
        p.append(f"image_id repetidos: {df.image_id[df.image_id.duplicated()].tolist()[:5]}")
    if df.sha256.duplicated().any():
        p.append(f"{int(df.sha256.duplicated().sum())} archivos con SHA-256 repetido (misma foto registrada dos veces)")
    # un racimo pertenece a una sola sesión y una sola clase
    s = df[df.tipo_foto == "dataset"]
    for col in ("session_id", "clase_real"):
        n = s.groupby("bunch_id")[col].nunique()
        if (n > 1).any():
            p.append(f"racimos con más de un {col}: {n[n > 1].index.tolist()[:5]}")
    return p
