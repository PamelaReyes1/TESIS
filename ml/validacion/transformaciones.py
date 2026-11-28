"""Transformaciones controladas sobre la foto ORIGINAL (antes del letterbox).

Las variantes son pruebas de estabilidad de UNA misma foto: nunca cuentan como
muestras independientes. Cada transformación tiene niveles "moderados" (lesiones
aún visibles) y "extremos" (prueba de estrés).
"""
from __future__ import annotations

import cv2
import numpy as np


def _u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def brillo(img, f):
    return _u8(img.astype(np.float32) * f)


def contraste(img, f):
    m = img.astype(np.float32).mean()
    return _u8((img.astype(np.float32) - m) * f + m)


def gamma(img, g):
    return _u8(255. * (img.astype(np.float32) / 255.) ** g)


def saturacion(img, f):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * f, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def sombra(img, fuerza):
    """Sombra lineal suave que oscurece la mitad izquierda hasta (1 - fuerza)."""
    h, w = img.shape[:2]
    rampa = np.clip(np.linspace(-0.5, 1.5, w), 0, 1)  # 0 a la izquierda, 1 a la derecha
    mapa = (1 - fuerza) + fuerza * rampa
    return _u8(img.astype(np.float32) * mapa[None, :, None])


def balance_blancos(img, k):
    """k > 0: cálido (más rojo, menos azul); k < 0: frío."""
    g = np.array([1 + k, 1.0, 1 - k], np.float32)
    return _u8(img.astype(np.float32) * g)


def rotacion(img, grados):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), grados, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def desplazamiento(img, frac):
    h, w = img.shape[:2]
    M = np.float32([[1, 0, frac * w], [0, 1, frac * h]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def zoom(img, s):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, s)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def desenfoque(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def ruido(img, sd, seed=0):
    rng = np.random.default_rng(seed)
    return _u8(img.astype(np.float32) + rng.normal(0, sd, img.shape))


def jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def resolucion(img, f):
    h, w = img.shape[:2]
    p = cv2.resize(img, (max(4, int(w * f)), max(4, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)


def encuadre(img, frac, seed=0):
    """Recorte descentrado que conserva `frac` del lado (cambio de encuadre)."""
    h, w = img.shape[:2]
    rng = np.random.default_rng(seed)
    ch, cw = int(h * frac), int(w * frac)
    y = int(rng.integers(0, h - ch + 1)); x = int(rng.integers(0, w - cw + 1))
    return img[y:y + ch, x:x + cw].copy()


# nombre -> (función, niveles, niveles moderados, valor identidad, etiqueta del eje)
CATALOGO = {
    "brillo": (brillo, [0.4, 0.6, 0.8, 1.2, 1.4, 1.8], {0.8, 1.2}, 1.0, "factor de brillo"),
    "contraste": (contraste, [0.4, 0.7, 1.3, 1.7], {0.7, 1.3}, 1.0, "factor de contraste"),
    "gamma": (gamma, [0.4, 0.7, 1.4, 2.2], {0.7, 1.4}, 1.0, "gamma"),
    "saturacion": (saturacion, [0.0, 0.5, 1.5, 2.2], {0.5, 1.5}, 1.0, "factor de saturación"),
    "sombra": (sombra, [0.2, 0.4, 0.6, 0.8], {0.2, 0.4}, 0.0, "intensidad de sombra"),
    "balance_blancos": (balance_blancos, [-0.35, -0.2, -0.1, 0.1, 0.2, 0.35], {-0.1, 0.1}, 0.0,
                        "desvío de balance de blancos (− frío, + cálido)"),
    "rotacion": (rotacion, [5, 10, 20, 45, 90, 180], {5, 10}, 0, "rotación (grados)"),
    "desplazamiento": (desplazamiento, [0.05, 0.1, 0.2, 0.3], {0.05, 0.1}, 0.0, "desplazamiento (fracción)"),
    "zoom": (zoom, [0.6, 0.8, 1.2, 1.5], {0.8, 1.2}, 1.0, "escala"),
    "desenfoque": (desenfoque, [1, 2, 4, 8], {1, 2}, 0, "sigma gaussiano (px)"),
    "ruido": (ruido, [5, 10, 20, 40], {5, 10}, 0, "desviación del ruido (niveles)"),
    "jpeg": (jpeg, [70, 40, 20, 8], {70, 40}, 100, "calidad JPEG"),
    "resolucion": (resolucion, [0.5, 0.25, 0.125, 0.0625], {0.5, 0.25}, 1.0, "factor de resolución"),
    "encuadre": (encuadre, [0.9, 0.8, 0.65, 0.5], {0.9, 0.8}, 1.0, "fracción conservada"),
}


def aplicar(nombre, img, nivel, seed=0):
    f = CATALOGO[nombre][0]
    if nombre in ("ruido", "encuadre"):
        return f(img, nivel, seed=seed)
    return f(img, nivel)


# ------------------------------------------------------------------ segmentación del racimo
def mascara_grabcut(rgb, semilla=12345):
    """Máscara binaria del primer plano a resolución original (mismo GrabCut que FastAPI,
    determinista). Devuelve (mascara uint8 {0,1}, fraccion, estado)."""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bx, by = max(2, int(w * .055)), max(2, int(h * .055))
    rect = (bx, by, w - 2 * bx, h - 2 * by)
    m = np.zeros((h, w), np.uint8)
    bg = np.zeros((1, 65), np.float64); fg = np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(semilla)
    cv2.grabCut(bgr, m, rect, bg, fg, 5, cv2.GC_INIT_WITH_RECT)
    b = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    k = max(3, int(min(w, h) * .012) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    b = cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)
    num, et, st, _ = cv2.connectedComponentsWithStats(b, 8)
    if num < 2:
        return b, 0.0, "sin_primer_plano"
    mayor = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    b = (et == mayor).astype(np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    fr = float(b.mean())
    estado = "ok" if .04 <= fr <= .70 else ("muy_pequena" if fr < .04 else "muy_grande")
    return b, fr, estado


def quitar_racimo(rgb, mask, dil=9):
    """Fondo sin racimo: inpainting de la región del racimo (aprox.; deja manchas)."""
    m = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil * 2 + 1, dil * 2 + 1)))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, (m * 255).astype(np.uint8), 7, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def componer(racimo_rgb, mask, fondo_rgb):
    s = cv2.GaussianBlur(mask.astype(np.float32), (5, 5), 0)[..., None]
    if fondo_rgb.shape != racimo_rgb.shape:
        fondo_rgb = cv2.resize(fondo_rgb, (racimo_rgb.shape[1], racimo_rgb.shape[0]))
    return _u8(racimo_rgb * s + fondo_rgb * (1 - s))


def transferir_color(rgb, media_obj, sd_obj):
    """Iguala media y desviación por canal Lab a las de otra sesión (conserva textura)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    m, s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    lab = (lab - m) / s * np.asarray(sd_obj) + np.asarray(media_obj)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def ocultar_mitad(rgb, mask, lado="izquierda"):
    yy, xx = np.where(mask > 0)
    out = rgb.copy()
    if len(xx) == 0:
        return out
    x1, x2, y1, y2 = xx.min(), xx.max(), yy.min(), yy.max()
    if lado == "izquierda":
        out[y1:y2 + 1, x1:(x1 + x2) // 2] = 127
    else:
        out[y1:(y1 + y2) // 2, x1:x2 + 1] = 127
    return out
