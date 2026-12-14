"""Hoja visual: para cada par de tomas de pliegues distintos con fotos casi idénticas (pHash <= 4), muestra la foto más
parecida de cada lado. Sirve para decidir a ojo si es el mismo racimo (contaminación) o solo la misma mesa y luz."""
from pathlib import Path
import cv2, numpy as np, pandas as pd
from comun_nuevo import W  # noqa: E402
inv = pd.read_csv(W / "00_auditoria/inventario_dataset.csv")
p2 = pd.read_csv(W / "01_particiones/particion_cv4_luz.csv")[["archivo", "pliegue", "excluida"]]
u = inv.merge(p2, on="archivo"); u = u[u.excluida.isna()].reset_index(drop=True)
H = np.array([[int(c, 16) >> s & 1 for c in h for s in (3, 2, 1, 0)] for h in u.phash], np.uint8)
d = (H[:, None] != H[None]).sum(-1)
pares = {}
for i, j in zip(*np.where(np.triu(d <= 4, 1))):
    if u.pliegue[i] == u.pliegue[j]: continue
    k = tuple(sorted((u.toma[i], u.toma[j])))
    if k not in pares or d[i, j] < pares[k][2]: pares[k] = (i, j, d[i, j])
filas = []
for (ta, tb), (i, j, dd) in sorted(pares.items()):
    n = int(((d <= 4) & (np.asarray(u.toma, object)[:, None] == ta) & (np.asarray(u.toma, object)[None] == tb)).sum())
    a = cv2.resize(cv2.imread(u.ruta[i]), (320, 240)); b = cv2.resize(cv2.imread(u.ruta[j]), (320, 240))
    f = np.hstack([a, np.full((240, 6, 3), 255, np.uint8), b])
    cv2.rectangle(f, (0, 0), (646, 18), (0, 0, 0), -1)
    cv2.putText(f, f"{ta} (pl {u.pliegue[i]})  vs  {tb} (pl {u.pliegue[j]})  dist {dd}  pares {n}", (4, 13), 0, .42, (255, 255, 255), 1)
    filas.append(f); print(ta, tb, dd, n)
img = np.vstack(filas)
cv2.imwrite(str(W / "06_tesis/figuras/pares_casi_identicos_entre_pliegues.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
