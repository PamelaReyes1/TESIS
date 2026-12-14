"""Hoja de contacto: foto central de cada escena (y su número de fotos), por clase, para revisión visual."""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
A = Path(sys.argv[1]); df = pd.read_csv(A / "inventario_dataset.csv")
for c, d in df.groupby("clase"):
    tiles = []
    for e, g in d.groupby("escena", sort=False):
        g = g.reset_index(drop=True)
        for k in sorted({0, len(g) // 2, len(g) - 1}):
            im = cv2.resize(cv2.imread(g.ruta[k]), (320, 240))
            t = f"{e} n={len(g)} #{k} {g.fecha_hora[k][11:16]} mad={g.madera_total[k]:.2f}"
            cv2.rectangle(im, (0, 0), (320, 18), (0, 0, 0), -1); cv2.putText(im, t, (3, 13), 0, .4, (255, 255, 255), 1)
            tiles.append(im)
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    filas = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    for k in range(0, len(filas), 6):
        cv2.imwrite(str(A / "hojas" / f"escenas_{c.replace(' ', '_')}_{k // 6 + 1}.jpg"), np.vstack(filas[k:k + 6]), [cv2.IMWRITE_JPEG_QUALITY, 80])
print("ok")
