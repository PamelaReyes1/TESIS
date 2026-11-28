"""Rutas, carga segura de modelos, preprocesamiento idéntico al entrenamiento y utilidades.

Reglas que este módulo hace cumplir:
* Los .keras originales solo se LEEN (se verifica su SHA-256 antes y después).
* Un solo modelo por proceso; compile=False; lotes pequeños; memoria GPU incremental.
* Preprocesamiento: el de la serie (letterbox_v1, 224, segmentacion='ninguna'),
  leído de configuracion.json de la serie, no supuesto.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ_ML = Path(__file__).resolve().parents[1]
if str(RAIZ_ML) not in sys.path:
    sys.path.insert(0, str(RAIZ_ML))

from uvas_ml.config import CLASES, Config  # noqa: E402
from uvas_ml.preprocesamiento import cargar_rgb, procesar_imagen, encuadrar  # noqa: E402

TESIS = Path("/mnt/c/Users/ASUS/Desktop/Pamela Tesis")
SERIE = TESIS / "experimentos_v3/04_ejecuciones/20261128_diagnostico_intra_sesion_letterbox_v1_224_v3.0.0"
MODELOS = {
    "visual": SERIE / "MobileNetV2_visual_s42/modelo_final.keras",
    "multimodal": SERIE / "MobileNetV2_multimodal_s42/modelo_final.keras",
}
NOMBRE = {"visual": "MobileNetV2 visual", "multimodal": "MobileNetV2 multimodal"}
SALIDA = TESIS / "validacion_mobilenetv2_v3"
CARPETAS = ["00_configuracion", "01_auditoria_modelos", "02_test_diagnostico", "03_dataset_externo",
            "04_validacion_externa", "05_robustez_visual", "06_dependencia_fondo", "07_gradcam",
            "08_ablacion_ambiental", "09_fuera_distribucion", "10_calibracion",
            "11_comparacion_estadistica", "12_rendimiento_computacional", "13_pruebas_individuales",
            "14_informe_final"]
CLASES = list(CLASES)
ABREV = {"Pudricion Alta": "Alta", "Pudricion leve": "Leve", "Sano": "Sano"}
COLOR_MODELO = {"visual": "#1f77b4", "multimodal": "#d62728"}


def carpeta(n: int | str) -> Path:
    nombre = CARPETAS[n] if isinstance(n, int) else n
    p = SALIDA / nombre
    p.mkdir(parents=True, exist_ok=True)
    return p


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def sha256(ruta) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def a_json(obj, ruta: Path) -> None:
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (Path, datetime, pd.Timestamp)):
            return str(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_suffix(ruta.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=conv), encoding="utf-8")
    os.replace(tmp, ruta)


def leer_json(ruta: Path):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def config_serie() -> dict:
    return leer_json(SERIE / "configuracion.json")


def cfg_pipeline() -> Config:
    c = config_serie()
    cfg = Config()
    cfg.modo_particion = c["modo_particion"]
    cfg.seed = c["seed"]
    cfg.tam = c["tam"]
    cfg.segmentacion = c["segmentacion"]
    return cfg


# ------------------------------------------------------------------ TensorFlow
def configurar_tf(cpu: bool = False):
    """Debe llamarse ANTES de cualquier otra importación de TensorFlow en el proceso."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass
    return tf, gpus


def cargar_modelo(clave: str):
    import tensorflow as tf
    ruta = MODELOS[clave]
    h0 = sha256(ruta)
    t0 = time.perf_counter()
    m = tf.keras.models.load_model(ruta, compile=False)
    dt = time.perf_counter() - t0
    if sha256(ruta) != h0:
        raise RuntimeError("El archivo del modelo cambió durante la carga")
    return m, {"ruta": str(ruta), "sha256": h0, "tiempo_carga_s": dt}


def liberar(*objs):
    import tensorflow as tf
    for o in objs:
        del o
    tf.keras.backend.clear_session()
    gc.collect()


def nombres_entradas(modelo) -> list[str]:
    return [t.name.split(":")[0] for t in modelo.inputs]


def predecir(modelo, X, E=None, lote: int = 8) -> np.ndarray:
    """X uint8/float (N,224,224,3) en [0,255]; E (N,2) [temp_c, hum_pct] o None (visual)."""
    import tensorflow as tf
    nombres = nombres_entradas(modelo)
    salida = []
    for i in range(0, len(X), lote):
        d = {"imagen_rgb_0_255": tf.convert_to_tensor(np.asarray(X[i:i + lote], np.float32))}
        if "ambiente_temp_c_hum_pct" in nombres:
            if E is None:
                raise ValueError("El modelo multimodal requiere temperatura y humedad explícitas")
            d["ambiente_temp_c_hum_pct"] = tf.convert_to_tensor(np.asarray(E[i:i + lote], np.float32))
        salida.append(np.asarray(modelo(d, training=False), np.float64))
    return np.concatenate(salida) if salida else np.zeros((0, len(CLASES)))


def preprocesar(rgb: np.ndarray, tam: int = 224) -> np.ndarray:
    arr, _ = procesar_imagen(rgb, tam, "ninguna")
    return arr


# ------------------------------------------------------------------ datos
def datos_diagnosticos(con_imagenes: bool = True):
    """Partición congelada (hashes verificados por cargar_particion) + tensores de la caché."""
    from uvas_ml.particiones import cargar_particion
    from uvas_ml.preprocesamiento import cargar_arreglos, preparar_cache
    cfg = cfg_pipeline()
    df, meta = cargar_particion(cfg)
    X = None
    if con_imagenes:
        preparar_cache(df.image_path.tolist(), cfg.dir_cache, cfg.tam, cfg.segmentacion, verbose=False)
        X = cargar_arreglos(df.image_path.tolist(), cfg.dir_cache, cfg.tam, cfg.segmentacion)
    return df, meta, X


def entropia(P) -> np.ndarray:
    P = np.clip(np.asarray(P, np.float64), 1e-12, 1)
    return -(P * np.log(P)).sum(1)


# ------------------------------------------------------------------ figuras
def plt_tesis():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 10,
                         "axes.titlesize": 11, "axes.grid": False})
    return plt


def guardar_fig(fig, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=300, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)


def gpu_memoria_mb():
    try:
        import tensorflow as tf
        if tf.config.list_physical_devices("GPU"):
            info = tf.config.experimental.get_memory_info("GPU:0")
            return info["current"] / 2**20, info["peak"] / 2**20
    except Exception:
        pass
    return None, None
