"""Refinado 2 de las máscaras con un modelo de fondo por sesión. La cámara está fija en cada sesión y el racimo
cambia de lugar entre tomas, así que la mediana (fuera de las máscaras v1) de una foto por toma da la mesa vacía.
Píxeles de la máscara iguales a la mesa (tras compensar la ganancia de cada foto) se quitan; después se cierran y
rellenan huecos para no quitar lesiones interiores. Escribe png2/ y amplía indice_mascaras.csv."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

A, M = Path(sys.argv[1]), Path(sys.argv[2]); (M / "png2").mkdir(exist_ok=True); (M / "fondos").mkdir(exist_ok=True)

def lab_y_mascara(r):
    import cv2
    bgr = cv2.imread(r["ruta"]); m = cv2.imread(str(M / "png" / (Path(r["archivo"]).stem + ".png")), 0) > 0
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32), m

def fondo_de(clase, filas):
    """Mediana enmascarada de una foto por toma (la central)."""
    import cv2
    pilas, mascs = [], []
    for r in filas:
        lab, m = lab_y_mascara(r)
        m = cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0      # excluir también sombras cercanas
        g = np.median(lab[..., 0][~m]); lab = lab.copy(); lab[..., 0] *= 128. / max(g, 1)   # ganancia de luz
        pilas.append(np.where(m[..., None], np.nan, lab)); mascs.append(m)
    st = np.stack(pilas); fondo = np.nanmedian(st, axis=0); cob = np.isfinite(st[..., 0]).sum(0)
    return fondo, cob

_CACHE = {}
def refinar(r):
    import cv2
    cv2.setNumThreads(1)
    k = r["clase"].replace(" ", "_")
    if k not in _CACHE:
        z = np.load(M / "fondos" / f"fondo_{k}.npz"); _CACHE[k] = (z["fondo"], z["cob"])
    fondo, cob = _CACHE[k]
    lab, m1 = lab_y_mascara(r)
    fuera = ~(cv2.dilate(m1.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0)
    g = np.median(lab[..., 0][fuera]); lab[..., 0] *= 128. / max(g, 1)
    d = np.sqrt(((lab - fondo) ** 2).sum(-1)); d[~np.isfinite(d)] = 999.; d[cob < 3] = 999.
    igual_mesa = (d < 14) & m1
    m2 = (m1 & ~igual_mesa).astype(np.uint8) * 255
    m2 = cv2.morphologyEx(m2, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    m2 = cv2.morphologyEx(m2, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    h, w = m2.shape; f = np.zeros((h + 2, w + 2), np.uint8); inv = m2.copy(); cv2.floodFill(inv, f, (0, 0), 255)
    m2 = m2 | cv2.bitwise_not(inv)
    n, et, st, _ = cv2.connectedComponentsWithStats(m2, 8)
    if n > 1:
        mx = st[1:, cv2.CC_STAT_AREA].max()
        m2 = np.isin(et, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= .1 * mx]).astype(np.uint8) * 255
    m2 = (m2 > 0) & m1 | (cv2.dilate(m2, np.ones((9, 9), np.uint8)) > 0) & m1     # nunca crece fuera de v1
    m2 = m2.astype(np.uint8) * 255
    cv2.imwrite(str(M / "png2" / (Path(r["archivo"]).stem + ".png")), m2)
    a1, a2 = m1.sum(), (m2 > 0).sum()
    return dict(archivo=r["archivo"], frac_mascara2=float(a2 / m1.size), quitado_por_fondo=float(1 - a2 / max(a1, 1)),
                igual_mesa_v1=float(igual_mesa.sum() / max(a1, 1)))

if __name__ == "__main__":
    inv = pd.read_csv(A / "inventario_dataset.csv")
    fondos = {}
    for c, d in inv.groupby("clase"):
        cen = [g.iloc[len(g) // 2] for _, g in d.groupby("toma")]
        fondos[c] = fondo_de(c, [x.to_dict() for x in cen])
        np.savez(M / "fondos" / f"fondo_{c.replace(' ', '_')}.npz", fondo=fondos[c][0], cob=fondos[c][1])
        import cv2
        f = np.nan_to_num(fondos[c][0]).copy(); f[..., 0] = np.clip(f[..., 0], 0, 255)
        cv2.imwrite(str(M / "fondos" / f"mesa_vacia_{c.replace(' ', '_')}.jpg"), cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR))
    tareas = inv[["archivo", "clase", "ruta"]].to_dict("records")
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(8) as p:
        R = p.map(refinar, tareas, chunksize=4)
    idx = pd.read_csv(M / "indice_mascaras.csv").drop(columns=["frac_mascara2", "quitado_por_fondo", "igual_mesa_v1"], errors="ignore")
    idx = idx.merge(pd.DataFrame(R), on="archivo")
    idx.to_csv(M / "indice_mascaras.csv", index=False, encoding="utf-8-sig")
    print(idx.groupby("clase")[["quitado_por_fondo", "igual_mesa_v1", "frac_mascara2"]].describe().T.round(3))
