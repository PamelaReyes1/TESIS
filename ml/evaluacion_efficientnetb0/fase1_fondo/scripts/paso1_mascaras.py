"""Paso 1: máscaras de producción y solo-racimo para el dataset v3 completo + fotos externas.
Guarda PNG por foto (en la carpeta de salida), un CSV índice y hojas de contacto para verificación visual."""
import csv, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from comun import (AUD, EXT, a640, leer_csv, mascara_produccion, mascara_racimo, resolver_externa, rgb_from_path)  # noqa

OUT = Path(sys.argv[1])


def lista():
    part = leer_csv(AUD / "particiones.csv")
    g2p = {p["grupo"]: p["particion"] for p in part}
    img_g = {d["ruta_original"]: d["grupo"] for d in leer_csv(AUD / "duplicados_potenciales.csv")}
    for p in part:
        img_g.setdefault(p["ruta_original"], p["grupo"])
    filas = []
    for r in leer_csv(AUD / "inventario_original.csv"):
        g = img_g[r["ruta_original"]]
        filas.append({"id": f"v3_{len(filas):04d}", "ruta": r["ruta_original"], "clase": r["clase"], "fuente": "v3",
                      "grupo": g, "particion": g2p[g], "etiqueta_estado": "carpeta_dataset"})
    for r in leer_csv(EXT):
        if r["etiqueta"] in ("Sano", "Pudricion leve", "Pudricion Alta"):
            ruta = resolver_externa(r["image_path"])
            if ruta:
                filas.append({"id": f"ext_{r['image_id']}", "ruta": ruta, "clase": r["etiqueta"], "fuente": "externa",
                              "grupo": "ext_" + r["grupo_racimo_provisional"], "particion": "externa",
                              "etiqueta_estado": r["estado_etiqueta"]})
    return filas


def trabajo(f):
    import cv2
    cv2.setNumThreads(1)
    comp = a640(rgb_from_path(f["ruta"]))
    t = time.perf_counter(); mp = mascara_produccion(comp); tp = time.perf_counter() - t
    t = time.perf_counter(); mr = mascara_racimo(comp); tr = time.perf_counter() - t
    d = OUT / "mascaras"
    if mp is not None:
        cv2.imwrite(str(d / f"{f['id']}_prod.png"), mp)
    if mr is not None:
        cv2.imwrite(str(d / f"{f['id']}_racimo.png"), mr)
    fp = float((mp > 0).mean()) if mp is not None else None
    fr = float((mr > 0).mean()) if mr is not None else None
    fuera = float(((mp > 0) & ~(mr > 0)).sum() / max((mp > 0).sum(), 1)) if mp is not None and mr is not None else None
    return {**f, "ok_prod": mp is not None, "ok_racimo": mr is not None, "frac_prod": fp, "frac_racimo": fr,
            "frac_mascara_prod_fuera_de_racimo": fuera, "t_prod_s": round(tp, 3), "t_racimo_s": round(tr, 3),
            "ancho": comp.shape[1], "alto": comp.shape[0]}


def hoja(filas, titulo, destino, n=24):
    import cv2
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    sel = [filas[i] for i in sorted(rng.choice(len(filas), min(n, len(filas)), replace=False))]
    cols = 6; rows = int(np.ceil(len(sel) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.6))
    for a in ax.ravel():
        a.axis("off")
    for a, f in zip(ax.ravel(), sel):
        comp = a640(rgb_from_path(f["ruta"])).astype(np.float32)
        img = comp.copy()
        for suf, color in (("prod", (255, 60, 60)), ("racimo", (60, 255, 60))):
            p = OUT / "mascaras" / f"{f['id']}_{suf}.png"
            if p.exists():
                m = cv2.imread(str(p), 0) > 0
                cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(img, cnt, -1, color, 3)
        mr = OUT / "mascaras" / f"{f['id']}_racimo.png"
        if mr.exists():
            m = cv2.imread(str(mr), 0) > 0
            img[~m] = img[~m] * .45
        a.imshow(np.clip(img, 0, 255).astype(np.uint8)); a.set_title(f"{f['id']} {f['clase'][:14]}", fontsize=7)
    fig.suptitle(titulo + "  |  rojo = mascara de produccion (GrabCut 640)  |  verde = mascara solo-racimo (fuera, oscurecido)", fontsize=9)
    fig.savefig(destino, dpi=70, bbox_inches="tight"); plt.close(fig)


def main():
    (OUT / "mascaras").mkdir(parents=True, exist_ok=False)
    filas = lista()
    print("fotos:", Counter((f["fuente"], f["clase"]) for f in filas), flush=True)
    t0 = time.time()
    with Pool(11) as p:
        R = p.map(trabajo, filas, chunksize=4)
    print(f"mascaras: {time.time() - t0:.0f}s", flush=True)
    with open(OUT / "indice_mascaras.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(R[0].keys())); w.writeheader(); w.writerows(R)
    (OUT / "hojas_contacto").mkdir()
    for fuente in ("v3", "externa"):
        for c in ("Pudricion Alta", "Pudricion leve", "Sano"):
            s = [r for r in R if r["fuente"] == fuente and r["clase"] == c]
            if s:
                hoja(s, f"{fuente} - {c}", OUT / "hojas_contacto" / f"{fuente}_{c.replace(' ', '_')}.png")
    agg = defaultdict(list)
    for r in R:
        if r["frac_mascara_prod_fuera_de_racimo"] is not None:
            agg[(r["fuente"], r["clase"])].append(r["frac_mascara_prod_fuera_de_racimo"])
    for k, v in sorted(agg.items()):
        print(k, "n", len(v), "mediana fraccion de la mascara de produccion FUERA del racimo:", round(float(np.median(v)), 3))
    print("fallos:", Counter((r["fuente"], r["ok_prod"], r["ok_racimo"]) for r in R))


if __name__ == "__main__":
    main()
