"""Utilidades del modelo nuevo. Independiente de modelo_ganador.keras: no lo carga ni usa sus pesos o predicciones."""
import os
from pathlib import Path
import numpy as np

# Carpeta de trabajo: por defecto la que contiene scripts/. Se cambia con UVAS_E3P2_DIR (resultados, máscaras, caché).
W = Path(os.environ.get("UVAS_E3P2_DIR", Path(__file__).resolve().parents[1]))
# Carpeta de los datos privados (dataset/, pruebas_manual/, ...): se cambia con UVAS_DATOS_DIR.
PT = Path(os.environ.get("UVAS_DATOS_DIR", W.parent))
CLASES = ["Pudricion Alta", "Pudricion leve", "Sano"]          # índice 0,1,2 (mismo orden que el servicio actual)
TAM_CACHE, TAM = 256, 224
GRIS = 127


def letterbox(img, tam=TAM_CACHE, fondo=GRIS):
    import cv2
    h, w = img.shape[:2]; f = tam / max(h, w)
    r = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    out = np.full((tam, tam) + img.shape[2:], fondo, img.dtype); y, x = (tam - r.shape[0]) // 2, (tam - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def caja_cuadrada(mascara, pad=.10):
    ys, xs = np.where(mascara > 0); h, w = mascara.shape
    if len(xs) == 0:
        return 0, 0, w, h
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    lado = int(max(x2 - x1, y2 - y1) * (1 + 2 * pad)); cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    lado = min(lado, max(h, w))
    x1, y1 = max(0, cx - lado // 2), max(0, cy - lado // 2); x2, y2 = min(w, x1 + lado), min(h, y1 + lado)
    return x1, y1, x2, y2


def mascara_suave(m, dil=9, blur=11):
    import cv2
    m = cv2.dilate((m > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil, dil)))
    return cv2.GaussianBlur(m, (blur, blur), 0)


def variantes(rgb, mascara):
    """Devuelve las tres entradas (256 px, RGB uint8) y la máscara del recorte:
    O = foto completa; R = recorte del racimo con su entorno real; N = recorte con fondo gris neutro."""
    O = letterbox(rgb)
    x1, y1, x2, y2 = caja_cuadrada(mascara)
    rec = rgb[y1:y2, x1:x2]; ms = mascara_suave(mascara)[y1:y2, x1:x2]
    R = letterbox(rec); M = letterbox(ms, fondo=0)
    a = M.astype(np.float32)[..., None] / 255.
    N = (R.astype(np.float32) * a + GRIS * (1 - a)).astype(np.uint8)
    return O, R, N, M


def mascara_sin_fondo_de_sesion(bgr):
    """Máscara utilizable en producción (sin modelo de mesa de la sesión): GrabCut 320 + semilla de color de baya
    + filtro de componentes. Es la 'v1' de 02_mascaras/scripts/mascaras.py."""
    import cv2
    cv2.setRNGSeed(0)
    h, w = bgr.shape[:2]; f = 320 / max(h, w)
    mini = cv2.resize(bgr, (max(32, round(w * f)), max(32, round(h * f))), interpolation=cv2.INTER_AREA)
    sh, sw = mini.shape[:2]; m = np.zeros((sh, sw), np.uint8); bx, by = int(sw * .055), int(sh * .055)
    cv2.grabCut(mini, m, (bx, by, sw - 2 * bx, sh - 2 * by), np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    base = np.where(cv2.resize(np.where((m == 1) | (m == 3), 255, 0).astype(np.uint8), (w, h)) >= 128, 255, 0).astype(np.uint8)
    k = max(3, int(min(h, w) * .012) | 1); ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    base = cv2.morphologyEx(cv2.morphologyEx(base, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    sem = ((H >= 30) & (H <= 85) & (S >= 40) & (V >= 35) & (base > 0)).astype(np.uint8) * 255
    sem = cv2.morphologyEx(sem, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if (sem > 0).sum() >= .08 * max((base > 0).sum(), 1):
        kk = max(9, int(min(h, w) * .045) | 1)
        z = cv2.morphologyEx(sem, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        ff = np.zeros((h + 2, w + 2), np.uint8); inv = z.copy(); cv2.floodFill(inv, ff, (0, 0), 255); z = z | cv2.bitwise_not(inv)
        z = cv2.dilate(z, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
        base = ((base > 0) & (z > 0)).astype(np.uint8) * 255
    n, et, st, _ = cv2.connectedComponentsWithStats(base, 8)
    if n < 2:
        return np.full((h, w), 255, np.uint8)                       # sin máscara: se usa la foto completa
    sm = [((et == i) & (sem > 0)).sum() for i in range(1, n)]; mx = st[1:, cv2.CC_STAT_AREA].max()
    keep = [i + 1 for i, s in enumerate(sm) if (s / st[i + 1, cv2.CC_STAT_AREA] >= .2 and st[i + 1, cv2.CC_STAT_AREA] >= .08 * mx) or s == max(sm)]
    m = np.isin(et, keep).astype(np.uint8) * 255
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
