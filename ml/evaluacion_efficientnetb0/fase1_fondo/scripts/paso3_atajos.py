"""Paso 3 (F1): ¿cuánta información de la clase hay SOLO en el fondo y SOLO en el racimo?
Regresión logística sobre histogramas de color, validación cruzada agrupada por grupo pHash, con
permutación de etiquetas por grupo como línea base. Sin redes neuronales; no toca el modelo."""
import csv, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from comun import CLASES, a640, leer_csv, rgb_from_path  # noqa

D = Path(sys.argv[1])


def feats(r):
    import cv2
    cv2.setNumThreads(1)
    comp = a640(rgb_from_path(r["ruta"]))
    m = cv2.imread(str(D / "mascaras" / f"{r['id']}_racimo2.png"), 0) > 0
    fondo = ~cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    hsv = cv2.cvtColor(comp, cv2.COLOR_RGB2HSV)
    out = []
    for zona in (fondo, m):
        px = hsv[zona]
        h = [np.histogram(px[:, c], bins=16, range=(0, 180 if c == 0 else 256))[0] / max(len(px), 1) for c in range(3)]
        rgb = comp[zona].astype(np.float32)
        out.append(np.concatenate(h + [rgb.mean(0) / 255, rgb.std(0) / 255]))
    return out


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    idx = [r for r in leer_csv(D / "indice_mascaras.csv") if r["fuente"] == "v3" and r.get("refinado") == "refinado"]
    with Pool(11) as p:
        F = p.map(feats, idx, chunksize=8)
    y = np.array([CLASES.index(r["clase"]) for r in idx]); g = np.array([r["grupo"] for r in idx])
    res = {"n_fotos": len(idx), "n_grupos": int(len(set(g)))}
    rng = np.random.default_rng(0)
    for k, nom in enumerate(("solo_fondo", "solo_racimo")):
        X = np.stack([f[k] for f in F])
        def cv(yy):
            pred = np.zeros_like(yy)
            for tr, te in GroupKFold(5).split(X, yy, g):
                mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=.5, class_weight="balanced"))
                mdl.fit(X[tr], yy[tr]); pred[te] = mdl.predict(X[te])
            return balanced_accuracy_score(yy, pred), pred
        ba, pred = cv(y)
        perms = []
        ug = np.unique(g); lab = {gg: y[g == gg][0] for gg in ug}
        for _ in range(30):
            sh = dict(zip(ug, rng.permutation([lab[gg] for gg in ug])))
            perms.append(cv(np.array([sh[gg] for gg in g]))[0])
        res[nom] = {"balanced_accuracy_cv_por_grupo": round(float(ba), 4),
                    "permutacion_por_grupo_media": round(float(np.mean(perms)), 4), "permutacion_p95": round(float(np.percentile(perms, 95)), 4),
                    "matriz": [[int(((y == a) & (pred == b)).sum()) for b in range(3)] for a in range(3)]}
    # Brillo/color medio del fondo por clase (descriptivo)
    Xf = np.stack([f[0] for f in F])
    res["fondo_rgb_medio_por_clase"] = {c: [round(float(v), 3) for v in Xf[y == k, -6:-3].mean(0)] for k, c in enumerate(CLASES)}
    res["racimo_rgb_medio_por_clase"] = {c: [round(float(v), 3) for v in np.stack([f[1] for f in F])[y == k, -6:-3].mean(0)] for k, c in enumerate(CLASES)}
    (D / "atajos_fondo_vs_racimo.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
