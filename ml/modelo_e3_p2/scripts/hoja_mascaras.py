"""Hojas de contacto de máscaras: fuera de la máscara oscurecido, contorno verde. Aleatorias fiables y no fiables."""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
A, M = Path(sys.argv[1]), Path(sys.argv[2]); (M / "hojas").mkdir(exist_ok=True)
inv = pd.read_csv(A / "inventario_dataset.csv"); idx = pd.read_csv(M / "indice_mascaras.csv").merge(inv[["archivo", "ruta", "toma"]])
def tile(r):
    im = cv2.imread(r.ruta).astype(np.float32); m = cv2.imread(str(M / "png" / (Path(r.archivo).stem + ".png")), 0) > 0
    im[~m] *= .35; im = im.astype(np.uint8)
    cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cnt, -1, (0, 255, 0), 2)
    im = cv2.resize(im, (256, 192)); cv2.rectangle(im, (0, 0), (256, 16), (0, 0, 0), -1)
    cv2.putText(im, f"{r.toma} {'OK' if r.fiable else 'NO'} sem={r.cobertura_semilla:.2f} mad={r.madera_en_mascara:.2f}", (2, 12), 0, .38, (255, 255, 255), 1)
    return im
def hoja(sel, nombre):
    t = [tile(r) for r in sel.itertuples()]
    while len(t) % 6: t.append(np.zeros_like(t[0]))
    cv2.imwrite(str(M / "hojas" / nombre), np.vstack([np.hstack(t[i:i + 6]) for i in range(0, len(t), 6)]), [cv2.IMWRITE_JPEG_QUALITY, 82])
for c, d in idx.groupby("clase"):
    k = c.replace(" ", "_")
    hoja(d[d.fiable].sample(min(30, d.fiable.sum()), random_state=0), f"fiables_{k}.jpg")
    if (~d.fiable).any(): hoja(d[~d.fiable].sample(min(18, (~d.fiable).sum()), random_state=0), f"no_fiables_{k}.jpg")
print(idx[~idx.fiable].groupby(["clase", "toma"]).size())
