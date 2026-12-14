"""Hoja de comparación v1 (rojo) frente a v2 con modelo de mesa (verde, fuera oscurecido) en tomas difíciles y al azar."""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
A, M = Path(sys.argv[1]), Path(sys.argv[2])
inv = pd.read_csv(A / "inventario_dataset.csv"); idx = pd.read_csv(M / "indice_mascaras.csv").merge(inv[["archivo", "ruta", "toma"]])
def tile(r):
    im = cv2.imread(r.ruta).astype(np.float32); st = Path(r.archivo).stem
    m1 = cv2.imread(str(M / "png" / f"{st}.png"), 0) > 0; m2 = cv2.imread(str(M / "png2" / f"{st}.png"), 0) > 0
    im[~m2] *= .35; im = im.astype(np.uint8)
    for m, col in ((m1, (0, 0, 255)), (m2, (0, 255, 0))):
        c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, c, -1, col, 2)
    im = cv2.resize(im, (256, 192)); cv2.rectangle(im, (0, 0), (256, 16), (0, 0, 0), -1)
    cv2.putText(im, f"{r.toma} quit={r.quitado_por_fondo:.2f}", (2, 12), 0, .4, (255, 255, 255), 1); return im
def hoja(sel, nombre):
    t = [tile(r) for r in sel.itertuples()]
    while len(t) % 6: t.append(np.zeros_like(t[0]))
    cv2.imwrite(str(M / "hojas" / nombre), np.vstack([np.hstack(t[i:i + 6]) for i in range(0, len(t), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 82])
dif = idx[idx.toma.isin(["L_T026", "L_T028", "L_T031", "L_T032", "A_T008", "A_T009"])].groupby("toma").sample(4, random_state=1)
hoja(dif, "v2_tomas_dificiles.jpg")
hoja(idx.groupby("clase").sample(8, random_state=3), "v2_azar.jpg")
hoja(idx.sort_values("quitado_por_fondo").tail(12), "v2_mas_recortadas.jpg")
