"""Máscara del racimo para las 1218 fotos (no usa ningún modelo): GrabCut a 320 px (semilla fija 0),
limpieza morfológica y refinado con semilla de color de baya (cierre + relleno de huecos, para NO quitar
lesiones interiores). Calcula indicadores de fiabilidad; las máscaras se revisan en hojas de contacto."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

A = Path(sys.argv[1]); OUT = Path(sys.argv[2]); (OUT / "png").mkdir(parents=True, exist_ok=True)

def rellenar(b):
    import cv2
    h, w = b.shape; f = np.zeros((h + 2, w + 2), np.uint8); inv = b.copy(); cv2.floodFill(inv, f, (0, 0), 255)
    return b | cv2.bitwise_not(inv)

def limpiar(b, minfrac=.08):
    import cv2
    k = max(3, int(min(b.shape) * .012) | 1); ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    b = cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)
    n, et, st, _ = cv2.connectedComponentsWithStats(b, 8)
    if n < 2: return None
    mx = st[1:, cv2.CC_STAT_AREA].max()
    return np.isin(et, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= max(30, minfrac * mx)]).astype(np.uint8) * 255

def trabajo(r):
    import cv2
    cv2.setNumThreads(1); cv2.setRNGSeed(0)
    bgr = cv2.imread(r["ruta"]); h, w = bgr.shape[:2]
    mini = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)
    m = np.zeros((240, 320), np.uint8); bx, by = int(320 * .055), int(240 * .055)
    cv2.grabCut(mini, m, (bx, by, 320 - 2 * bx, 240 - 2 * by), np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
    base = np.where((m == 1) | (m == 3), 255, 0).astype(np.uint8)
    base = np.where(cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR) >= 128, 255, 0).astype(np.uint8)
    base = limpiar(base)
    res = dict(archivo=r["archivo"], clase=r["clase"])
    if base is None:
        return {**res, "estado": "sin_mascara"}
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    semilla = ((H >= 30) & (H <= 85) & (S >= 40) & (V >= 35) & (base > 0)).astype(np.uint8) * 255   # madera de la mesa: H 16-26
    semilla = cv2.morphologyEx(semilla, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cob = (semilla > 0).sum() / max((base > 0).sum(), 1)
    if cob >= .08:
        k = max(9, int(min(h, w) * .045) | 1)
        zona = rellenar(cv2.morphologyEx(semilla, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
        zona = cv2.dilate(zona, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
        m2 = limpiar(((base > 0) & (zona > 0)).astype(np.uint8) * 255) 
        m2 = base if m2 is None else m2
    else:
        m2 = base
    # componentes sin color de baya (tablas claras de la mesa) fuera; se conserva el de más semilla
    n, et, st, _ = cv2.connectedComponentsWithStats(m2, 8)
    if n > 2:
        sem = [((et == i) & (semilla > 0)).sum() for i in range(1, n)]
        keep = [i + 1 for i, s_ in enumerate(sem) if s_ / st[i + 1, cv2.CC_STAT_AREA] >= .2 or s_ == max(sem)]
        m2 = np.isin(et, keep).astype(np.uint8) * 255
    m2 = cv2.dilate(m2, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))     # margen para no cortar bordes de bayas
    cv2.imwrite(str(OUT / "png" / (Path(r["archivo"]).stem + ".png")), m2)
    mm = m2 > 0; frac = float(mm.mean())
    madera = (H >= 5) & (H <= 24) & (S >= 60) & (V >= 50)
    cnt, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = sum(cv2.contourArea(c) for c in cnt); hull = sum(cv2.contourArea(cv2.convexHull(c)) for c in cnt)
    borde = np.zeros_like(mm); borde[:4], borde[-4:], borde[:, :4], borde[:, -4:] = True, True, True, True
    ys, xs = np.where(mm)
    return {**res, "estado": "ok", "frac_mascara": frac, "cobertura_semilla": float(cob),
            "frac_base": float((base > 0).mean()), "madera_en_mascara": float(madera[mm].mean()),
            "verde_en_mascara": float(((H >= 30) & (H <= 85) & (S >= 40))[mm].mean()),
            "solidez": float(area / hull) if hull else 0., "n_componentes": len(cnt),
            "toca_borde": float(mm[borde].mean()),
            "caja": f"{xs.min()},{ys.min()},{xs.max() + 1},{ys.max() + 1}"}

if __name__ == "__main__":
    inv = pd.read_csv(A / "inventario_dataset.csv")
    filas = inv[["archivo", "clase", "ruta"]].to_dict("records")
    with Pool(11) as p:
        R = p.map(trabajo, filas, chunksize=6)
    df = pd.DataFrame(R)
    df["fiable"] = (df.estado == "ok") & df.frac_mascara.between(.03, .65) & (df.madera_en_mascara < .20) & \
                   (df.cobertura_semilla >= .25) & (df.toca_borde < .25)
    df.to_csv(OUT / "indice_mascaras.csv", index=False, encoding="utf-8-sig")
    print(df.groupby("clase")[["frac_mascara", "cobertura_semilla", "madera_en_mascara", "solidez"]].median().round(3))
    print(df.groupby("clase").fiable.agg(["sum", "size"]))
    print(df.estado.value_counts())
