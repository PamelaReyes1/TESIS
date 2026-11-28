"""Grad-CAM sobre la última activación convolucional del backbone (entrada de 'gap_visual').

El mapa indica qué regiones aumentan la puntuación de la clase; NO es una máscara
de pudrición ni una explicación causal. En el modelo multimodal solo explica la
rama visual; la contribución ambiental se mide aparte con ablaciones.
"""
from __future__ import annotations

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import CLASES
from .modelos import entradas_modelo


def gradcam(modelo, imagenes, ambiente, clase_idx):
    """Una imagen por paso: evita agotar la memoria de GPUs de 4 GB."""
    import tensorflow as tf
    gap = modelo.get_layer("gap_visual")
    sub = tf.keras.Model(modelo.inputs, [gap.input, modelo.output])
    cams = []
    for k in range(len(imagenes)):
        x = entradas_modelo(modelo, tf.convert_to_tensor(imagenes[k:k + 1], tf.float32),
                            tf.convert_to_tensor(ambiente[k:k + 1], tf.float32))
        with tf.GradientTape() as tape:
            fmap, pred = sub(x, training=False)
            punt = tf.cast(pred, tf.float32)[0, int(clase_idx[k])]
        grads = tf.cast(tape.gradient(punt, fmap), tf.float32)
        fmap = tf.cast(fmap, tf.float32)
        pesos = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(pesos * fmap, axis=-1)).numpy()[0]
        cams.append(cam / (cam.max() + 1e-9))
    return np.stack(cams)


def energia_en_borde(cam, ancho_borde=0.15) -> np.ndarray:
    """Fracción de la activación en la franja exterior de la imagen (aprox. fondo)."""
    h, w = cam.shape[1:]
    bh, bw = max(1, int(h * ancho_borde)), max(1, int(w * ancho_borde))
    m = np.ones((h, w), bool); m[bh:h - bh, bw:w - bw] = False
    return (cam * m).sum((1, 2)) / (cam.sum((1, 2)) + 1e-9)


def figura_gradcam(modelo, imagenes, ambiente, y, P, ruta, titulo, n=12):
    pred = P.argmax(1); conf = P.max(1)
    err = np.where(pred != y)[0]; ok = np.where(pred == y)[0]
    sel = np.concatenate([err[np.argsort(-conf[err])][:n // 2], ok[np.argsort(-conf[ok])][:n - min(len(err), n // 2)]])
    if len(sel) == 0:
        return {}
    cams = gradcam(modelo, imagenes[sel], ambiente[sel], pred[sel])
    cols = 4; filas = int(np.ceil(len(sel) / cols))
    fig, axs = plt.subplots(filas, cols, figsize=(4 * cols, 4.2 * filas))
    for k, ax in enumerate(np.atleast_1d(axs).ravel()):
        ax.axis("off")
        if k >= len(sel):
            continue
        i = sel[k]
        mapa = cv2.resize(cams[k], imagenes.shape[1:3])
        color = cv2.applyColorMap(np.uint8(255 * mapa), cv2.COLORMAP_JET)[..., ::-1]
        ax.imshow((0.6 * imagenes[i] + 0.4 * color).astype(np.uint8))
        ax.set_title(f"Real: {CLASES[y[i]]}\nPred: {CLASES[pred[i]]} ({conf[i]:.0%})",
                     color="green" if pred[i] == y[i] else "red", fontsize=9)
    fig.suptitle(titulo + "\n(Grad-CAM: regiones que influyen en la puntuación, no máscara de pudrición)")
    fig.tight_layout(); fig.savefig(ruta, dpi=170); plt.close(fig)
    return {"energia_borde_media": float(energia_en_borde(cams).mean()), "n_mapas": int(len(sel))}
