"""Una miniatura (foto central) por toma, para estimar a mano qué tomas son el mismo racimo físico."""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
A = Path(sys.argv[1]); df = pd.read_csv(A / "inventario_dataset.csv")
for c, d in df.groupby("clase"):
    tiles = []
    for t, g in d.groupby("toma"):
        g = g.reset_index(drop=True); im = cv2.resize(cv2.imread(g.ruta[len(g) // 2]), (256, 192))
        cv2.rectangle(im, (0, 0), (256, 16), (0, 0, 0), -1)
        cv2.putText(im, f"{t} n={len(g)} {g.fecha_hora[0][11:16]}", (3, 12), 0, .42, (255, 255, 255), 1); tiles.append(im)
    while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
    filas = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    for k in range(0, len(filas), 4):
        cv2.imwrite(str(A / "hojas" / f"tomas_{c.replace(' ', '_')}_{k // 4 + 1}.jpg"), np.vstack(filas[k:k + 4]), [cv2.IMWRITE_JPEG_QUALITY, 85])
