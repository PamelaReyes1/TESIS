"""Hoja de contacto de las 70 externas (número, resolución, clase provisional) para clasificar su origen a mano."""
import cv2, numpy as np, pandas as pd
from pathlib import Path
from comun_nuevo import W  # noqa: E402
e = pd.read_csv(W / "01_particiones/conjunto_externo.csv"); e = e[e.incluida].reset_index(drop=True)
t = []
for i, r in e.iterrows():
    im = cv2.imread(r.ruta); h, w = im.shape[:2]; f = 220 / max(h, w)
    im = cv2.resize(im, (int(w * f), int(h * f))); c = np.zeros((190, 230, 3), np.uint8)
    c[24:24 + im.shape[0], 5:5 + im.shape[1]] = im[:166] if im.shape[0] > 166 else im
    cv2.putText(c, f"#{i} {r.clase[:10]} {w}x{h}", (3, 15), 0, .4, (255, 255, 255), 1); t.append(c)
while len(t) % 7: t.append(np.zeros_like(t[0]))
img = np.vstack([np.hstack(t[k:k + 7]) for k in range(0, len(t), 7)])
for k in range(0, img.shape[0], 190 * 5):
    cv2.imwrite(str(W / f"05_diagnostico/paneles/externas_{k // 950 + 1}.jpg"), img[k:k + 950], [cv2.IMWRITE_JPEG_QUALITY, 85])
