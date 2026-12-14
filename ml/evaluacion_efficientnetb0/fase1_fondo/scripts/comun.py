"""Funciones comunes de la Fase 1 (diagnóstico de dependencia del fondo). Solo lectura del modelo y fotos."""
import csv, hashlib, json, os, sys
from pathlib import Path
import numpy as np

import os  # noqa: E402
SRV = Path(os.environ["UVAS_FASTAPI_DIR"])  # copia local de servicio-ia-uvas
sys.path.insert(0, str(SRV))
from app.preprocessing import encuadrar, encuadrar_mascara, procesar_imagen, rgb_from_path  # noqa: E402,F401

MODELO = SRV / "models/modelo_ganador.keras"
CLASES = json.loads((SRV / "models/metadata_modelo_ganador.json").read_text(encoding="utf-8"))["clases"]
PESO_TTA = .75
PT = Path(os.environ["UVAS_DATOS_DIR"])
AUD = Path(os.environ["UVAS_AUDITORIA_DIR"])  # particiones del EfficientNetB0
EXT = PT / "validacion_mobilenetv2_v3/15_etiquetado_externo/etiquetas_externas.csv"
REUBICADAS = PT / "pruebas_manual/entrada"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def a640(rgb):
    """Imagen de trabajo de FastAPI: lado mayor 640 con INTER_AREA (no amplía)."""
    import cv2
    h, w = rgb.shape[:2]
    f = min(1., 640 / max(h, w))
    return cv2.resize(rgb, (max(32, int(round(w * f))), max(32, int(round(h * f)))), interpolation=cv2.INTER_AREA)


def _grabcut(mini, it, margen, semilla):
    import cv2
    cv2.setRNGSeed(semilla)
    sh, sw = mini.shape[:2]
    bx, by = max(2, int(sw * margen)), max(2, int(sh * margen))
    m = np.zeros((sh, sw), np.uint8)
    cv2.grabCut(cv2.cvtColor(mini, cv2.COLOR_RGB2BGR), m, (bx, by, sw - 2 * bx, sh - 2 * by),
                np.zeros((1, 65)), np.zeros((1, 65)), it, cv2.GC_INIT_WITH_RECT)
    return np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def _limpiar(b):
    import cv2
    h, w = b.shape
    k = max(3, int(min(w, h) * .012) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    b = cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)
    num, et, st, _ = cv2.connectedComponentsWithStats(b, 8)
    if num < 2:
        return None
    mx = int(st[1:, cv2.CC_STAT_AREA].max())
    val = [i for i in range(1, num) if st[i, cv2.CC_STAT_AREA] >= max(30, .08 * mx)]
    return np.isin(et, val).astype(np.uint8) * 255


def mascara_produccion(comp):
    """Máscara exacta de FastAPI (GrabCut 640, 5 it, margen 5,5 %) con semilla fija 0, en coordenadas de comp."""
    b = _limpiar(_grabcut(comp, 5, .055, 0))
    if b is None or not (.04 <= (b > 0).mean() <= .89):
        return None
    return b


def mascara_racimo(comp, dilatar_px=3):
    """Máscara APROXIMADA solo-racimo: GrabCut a 320 px (alternativa B1), reescalada a comp y dilatada
    unos píxeles para no cortar bordes de bayas. Se verifica visualmente; no sustituye máscaras anotadas."""
    import cv2
    h, w = comp.shape[:2]
    f = min(1., 320 / max(h, w))
    mini = cv2.resize(comp, (max(32, int(round(w * f))), max(32, int(round(h * f)))), interpolation=cv2.INTER_AREA)
    b = _grabcut(mini, 5, .055, 0)
    b = np.where(cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR) >= 128, 255, 0).astype(np.uint8)
    b = _limpiar(b)
    if b is None or not (.02 <= (b > 0).mean() <= .89):
        return None
    if dilatar_px:
        b = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilatar_px + 1,) * 2))
    return b


def entrada_desde_mascara(comp, mascara, fondo=127, tam=224):
    """Mismo formato que el entrenamiento: recorte bbox+padding, máscara suavizada, fondo, letterbox 224.
    fondo: int (gris), array RGB del tamaño de comp (textura/desenfoque). Devuelve (entrada, mascara224, caja)."""
    import cv2
    ch, cw = comp.shape[:2]
    yy, xx = np.where(mascara > 0)
    x1, x2, y1, y2 = int(xx.min()), int(xx.max()) + 1, int(yy.min()), int(yy.max()) + 1
    pad = max(3, int(.055 * max(x2 - x1, y2 - y1)))
    x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(cw, x2 + pad), min(ch, y2 + pad)
    s = cv2.GaussianBlur(mascara, (5, 5), 0).astype(np.float32)[..., None] / 255.
    fd = np.full_like(comp, fondo, dtype=np.float32) if np.isscalar(fondo) else fondo.astype(np.float32)
    pp = (comp.astype(np.float32) * s + fd * (1 - s)).astype(np.uint8)
    return encuadrar(pp[y1:y2, x1:x2], tam), encuadrar_mascara(mascara[y1:y2, x1:x2], tam), (x1, y1, x2, y2)


def entrada_produccion(comp):
    """Entrada exacta de FastAPI (con semilla 0) + máscara de producción + caja de recorte."""
    m = mascara_produccion(comp)
    if m is None:
        return encuadrar(comp, 224), None, None, None
    x, m224, caja = entrada_desde_mascara(comp, m)
    return x, m224, caja, m


def proyectar(mascara_comp, caja, tam=224):
    """Proyecta una máscara en coordenadas de comp al espacio 224 de una entrada recortada con 'caja'."""
    x1, y1, x2, y2 = caja
    return encuadrar_mascara(mascara_comp[y1:y2, x1:x2], tam)


def fondo_inpaint(comp, mascara, dil=15):
    """Fondo sin uvas: inpainting (Telea) sobre la máscara dilatada."""
    import cv2
    m = cv2.dilate(mascara, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1,) * 2))
    return cv2.inpaint(comp, m, 7, cv2.INPAINT_TELEA)


def pegar(comp_racimo, mascara, fondo_rgb):
    """Racimo (y su máscara suavizada) sobre otro fondo del mismo tamaño."""
    import cv2
    s = cv2.GaussianBlur(mascara, (5, 5), 0).astype(np.float32)[..., None] / 255.
    return (comp_racimo.astype(np.float32) * s + fondo_rgb.astype(np.float32) * (1 - s)).astype(np.uint8)


def ajustar(fondo, shape):
    """Recorta/escala un fondo al tamaño (h, w) cubriendo todo el lienzo."""
    import cv2
    h, w = shape[:2]
    fh, fw = fondo.shape[:2]
    f = max(h / fh, w / fw)
    r = cv2.resize(fondo, (int(np.ceil(fw * f)), int(np.ceil(fh * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y0:y0 + h, x0:x0 + w]


def cargar_modelo():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    return tf.keras.models.load_model(str(MODELO), compile=False)


def predecir(modelo, X, lote=32):
    """TTA de producción: 0,75 original + 0,25 reflejo horizontal. X: N x 224 x 224 x 3 uint8."""
    X = np.asarray(X, np.float32)
    p = modelo.predict(np.concatenate([X, X[:, :, ::-1]]), batch_size=lote, verbose=0)
    return PESO_TTA * p[:len(X)] + (1 - PESO_TTA) * p[len(X):]


def leer_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def resolver_externa(ruta):
    p = Path(ruta)
    if p.exists():
        return str(p)
    q = REUBICADAS / p.name
    return str(q) if q.exists() else None
