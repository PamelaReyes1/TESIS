"""Paso 1b: refina la máscara solo-racimo con una semilla de color de baya (sin quitar lesiones interiores).
racimo2 = racimo ∩ dilatar(rellenar_huecos(cierre(semilla_baya)))
Si la semilla cubre < 30 % de la máscara base (p. ej. racimo muy marrón), se conserva la base ('sin_refinar')."""
import csv, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from comun import a640, leer_csv, rgb_from_path  # noqa
from paso1_mascaras import hoja  # noqa
import paso1_mascaras

D = Path(sys.argv[1])
paso1_mascaras.OUT = D


def rellenar(b):
    import cv2
    h, w = b.shape
    f = np.zeros((h + 2, w + 2), np.uint8); inv = b.copy()
    cv2.floodFill(inv, f, (0, 0), 255)
    return b | cv2.bitwise_not(inv)


def refinar(r):
    import cv2
    cv2.setNumThreads(1)
    p = D / "mascaras" / f"{r['id']}_racimo.png"
    if not p.exists():
        return {**r, "refinado": "sin_mascara"}
    base = cv2.imread(str(p), 0)
    comp = a640(rgb_from_path(r["ruta"]))
    hsv = cv2.cvtColor(comp, cv2.COLOR_RGB2HSV)
    semilla = ((hsv[..., 0] >= 40) & (hsv[..., 0] <= 85) & (hsv[..., 1] >= 45) & (hsv[..., 2] >= 50) & (base > 0)).astype(np.uint8) * 255
    semilla = cv2.morphologyEx(semilla, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    frac = (semilla > 0).sum() / max((base > 0).sum(), 1)
    if r['fuente'] != 'v3' or frac < .08:
        cv2.imwrite(str(D / "mascaras" / f"{r['id']}_racimo2.png"), base)
        return {**r, "refinado": "sin_refinar", "frac_semilla": round(float(frac), 3), "frac_eliminada": 0.0}
    k = max(9, int(min(comp.shape[:2]) * .045) | 1)
    zona = cv2.morphologyEx(semilla, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    zona = rellenar(zona)
    zona = cv2.dilate(zona, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    m2 = ((base > 0) & (zona > 0)).astype(np.uint8) * 255
    num, et, st, _ = cv2.connectedComponentsWithStats(m2, 8)
    if num > 1:
        mx = st[1:, cv2.CC_STAT_AREA].max()
        m2 = np.isin(et, [i for i in range(1, num) if st[i, cv2.CC_STAT_AREA] >= .08 * mx]).astype(np.uint8) * 255
    cv2.imwrite(str(D / "mascaras" / f"{r['id']}_racimo2.png"), m2)
    return {**r, "refinado": "refinado", "frac_semilla": round(float(frac), 3),
            "frac_eliminada": round(float(1 - (m2 > 0).sum() / max((base > 0).sum(), 1)), 3)}


def main():
    idx = leer_csv(D / "indice_mascaras.csv")
    with Pool(11) as p:
        R = p.map(refinar, idx, chunksize=8)
    with open(D / "indice_mascaras.csv", "w", newline="", encoding="utf-8-sig") as fh:
        campos = list(dict.fromkeys(k for r in R for k in r))
        w = csv.DictWriter(fh, fieldnames=campos); w.writeheader(); w.writerows(R)
    print(Counter((r["fuente"], r["clase"], r["refinado"]) for r in R))
    for fu in ("v3", "externa"):
        for c in ("Pudricion Alta", "Pudricion leve", "Sano"):
            v = [float(r["frac_eliminada"]) for r in R if r["fuente"] == fu and r["clase"] == c and r.get("frac_eliminada") not in (None, "")]
            if v:
                print(fu, c, "mediana fraccion eliminada de la mascara base:", round(float(np.median(v)), 3))
    # Hojas de contacto de la máscara refinada (verde) frente a producción (rojo)
    import shutil
    for f in (D / "mascaras").glob("*_racimo.png"):
        pass
    orig = paso1_mascaras.hoja
    def hoja2(filas, titulo, destino, n=24):
        import cv2
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        rng = np.random.default_rng(0)
        sel = [filas[i] for i in sorted(rng.choice(len(filas), min(n, len(filas)), replace=False))]
        cols = 6; rows = int(np.ceil(len(sel) / cols))
        fig, ax = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.6))
        for a in ax.ravel():
            a.axis("off")
        for a, f in zip(ax.ravel(), sel):
            comp = a640(rgb_from_path(f["ruta"])).astype(np.float32); img = comp.copy()
            for suf, color in (("prod", (255, 60, 60)), ("racimo2", (60, 255, 60))):
                p = D / "mascaras" / f"{f['id']}_{suf}.png"
                if p.exists():
                    m = cv2.imread(str(p), 0) > 0
                    cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(img, cnt, -1, color, 3)
                    if suf == "racimo2":
                        img[~m] = img[~m] * .45
            a.imshow(np.clip(img, 0, 255).astype(np.uint8)); a.set_title(f"{f['id'][-18:]} {f['clase'][:14]} {f.get('refinado','')}", fontsize=7)
        fig.suptitle(titulo + " | rojo = produccion | verde = solo-racimo REFINADA (fuera, oscurecido)", fontsize=9)
        fig.savefig(destino, dpi=70, bbox_inches="tight"); plt.close(fig)
    for fu in ("v3", "externa"):
        for c in ("Pudricion Alta", "Pudricion leve", "Sano"):
            s = [r for r in R if r["fuente"] == fu and r["clase"] == c and r["refinado"] != "sin_mascara"]
            if s:
                hoja2(s, f"{fu} - {c}", D / "hojas_contacto" / f"REFINADA_{fu}_{c.replace(' ', '_')}.png")


if __name__ == "__main__":
    main()
