"""Preprocesamiento compartido por entrenamiento e inferencia.

Las funciones `encuadrar` y `procesar_imagen` reproducen exactamente las del
microservicio FastAPI (servicio-ia-uvas/app/preprocessing.py, versión grabcut_v1)
para que el tensor que recibe la red sea el mismo en ambos lados.

Diferencia deliberada respecto del script anterior: el resultado se guarda en
caché como arreglo uint8 sin pérdida (.npy), no como JPEG recomprimido. Así el
entrenamiento ve exactamente el mismo arreglo RGB que la inferencia en memoria.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

VERSION_PREPROCESAMIENTO = {"ninguna": "letterbox_v1", "grabcut": "grabcut_v2_determinista"}
SEMILLA_GRABCUT = 12345


def cargar_rgb(ruta) -> np.ndarray:
    with Image.open(ruta) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"))


def encuadrar(rgb: np.ndarray, tam: int = 224, fondo: int = 127) -> np.ndarray:
    alto, ancho = rgb.shape[:2]
    if alto < 1 or ancho < 1:
        raise ValueError("Imagen sin dimensiones")
    escala = min(tam / ancho, tam / alto)
    nw, nh = max(1, round(ancho * escala)), max(1, round(alto * escala))
    interp = cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR
    red = cv2.resize(rgb, (nw, nh), interpolation=interp)
    lienzo = np.full((tam, tam, 3), fondo, np.uint8)
    x, y = (tam - nw) // 2, (tam - nh) // 2
    lienzo[y:y + nh, x:x + nw] = red
    return lienzo


def procesar_imagen(rgb: np.ndarray, tam: int = 224, modo: str = "ninguna",
                    max_lado_segmentacion: int = 640):
    """Devuelve (rgb_uint8 tam x tam, diagnostico). Idéntico a FastAPI (sin máscara)."""
    h, w = rgb.shape[:2]
    diag = {"estado": "sin_segmentacion", "fraccion_primer_plano": None}
    if modo == "ninguna":
        return encuadrar(rgb, tam), diag
    if modo != "grabcut":
        raise ValueError(f"Modo no soportado: {modo}")
    try:
        factor = min(1., max_lado_segmentacion / max(h, w))
        sw = max(32, int(round(w * factor)))
        sh = max(32, int(round(h * factor)))
        mini = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(mini, cv2.COLOR_RGB2BGR)
        borde_x, borde_y = max(2, int(sw * .055)), max(2, int(sh * .055))
        rect = (borde_x, borde_y, sw - 2 * borde_x, sh - 2 * borde_y)
        mascara = np.zeros((sh, sw), np.uint8)
        bg = np.zeros((1, 65), np.float64)
        fg = np.zeros((1, 65), np.float64)
        # GrabCut inicializa sus GMM con el RNG global de OpenCV: sin semilla, la MISMA
        # foto produce máscaras distintas en cada llamada (~55 % de píxeles cambian).
        cv2.setRNGSeed(SEMILLA_GRABCUT)
        cv2.grabCut(bgr, mascara, rect, bg, fg, 5, cv2.GC_INIT_WITH_RECT)
        binaria = np.where((mascara == cv2.GC_FGD) | (mascara == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        k = max(3, int(min(sw, sh) * .012) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel)
        binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)
        num, etiquetas, stats, _ = cv2.connectedComponentsWithStats(binaria, 8)
        if num < 2:
            raise ValueError("Sin primer plano detectable")
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(max(areas))
        validos = [i for i in range(1, num) if stats[i, cv2.CC_STAT_AREA] >= max(30, .08 * max_area)]
        limpio = np.isin(etiquetas, validos).astype(np.uint8) * 255
        fraccion = float((limpio > 0).mean())
        diag["fraccion_primer_plano"] = round(fraccion, 5)
        if not (.04 <= fraccion <= .89):
            raise ValueError(f"Máscara no confiable ({fraccion:.3f})")
        yy, xx = np.where(limpio > 0)
        x1, x2 = int(xx.min()), int(xx.max()) + 1
        y1, y2 = int(yy.min()), int(yy.max()) + 1
        pad = max(3, int(.055 * max(x2 - x1, y2 - y1)))
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(sw, x2 + pad), min(sh, y2 + pad)
        suave = cv2.GaussianBlur(limpio, (5, 5), 0).astype(np.float32) / 255.
        primer_plano = (mini.astype(np.float32) * suave[..., None]
                        + 127 * (1 - suave[..., None])).astype(np.uint8)
        diag["estado"] = "grabcut_ok"
        return encuadrar(primer_plano[y1:y2, x1:x2], tam), diag
    except (cv2.error, ValueError) as exc:
        diag["estado"] = "fallback_original"
        diag["motivo"] = str(exc)[:180]
        return encuadrar(rgb, tam), diag


def ruta_cache(dir_cache: Path, ruta_original: str, tam: int, modo: str) -> Path:
    ident = hashlib.sha256(f"{ruta_original}|{tam}|{VERSION_PREPROCESAMIENTO[modo]}".encode()).hexdigest()[:24]
    return dir_cache / f"{VERSION_PREPROCESAMIENTO[modo]}_{tam}" / f"{ident}.npy"


def preparar_cache(rutas, dir_cache: Path, tam: int, modo: str, verbose: bool = True):
    """Preprocesa y guarda cada imagen una sola vez. Devuelve lista de diagnósticos."""
    diags = []
    for i, r in enumerate(rutas, 1):
        destino = ruta_cache(dir_cache, str(r), tam, modo)
        if destino.exists():
            diags.append({"ruta_original": str(r), "cache": str(destino), "estado": "en_cache"})
            continue
        arr, diag = procesar_imagen(cargar_rgb(r), tam, modo)
        destino.parent.mkdir(parents=True, exist_ok=True)
        tmp = destino.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(destino)
        diags.append({"ruta_original": str(r), "cache": str(destino), **diag})
        if verbose and (i % 200 == 0 or i == len(rutas)):
            print(f"  preprocesadas {i}/{len(rutas)} ({modo})")
    return diags


def cargar_arreglos(rutas, dir_cache: Path, tam: int, modo: str) -> np.ndarray:
    return np.stack([np.load(ruta_cache(dir_cache, str(r), tam, modo)) for r in rutas]).astype(np.uint8)
