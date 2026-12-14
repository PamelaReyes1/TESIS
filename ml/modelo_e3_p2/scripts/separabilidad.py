"""¿Hay diferencia VISUAL entre Sano y Pudrición leve cuando la luz es la misma? (no entrena redes profundas)

Sondas lineales (regresión logística) sobre características congeladas de MobileNetV3Large-ImageNet del recorte
del racimo (entrada R con máscara v1), validadas dejando fuera una TOMA cada vez (LeaveOneGroupOut):
  S1  leve oscura (79) vs Sano oscura (brillo_mesa <= 45): misma luz y misma mesa
  S2  leve vs Sano completas (luz confundida), referencia
  S3  igual que C2: entrenar con leve iluminada + Sano y evaluar en leve oscura (cambio de luz no visto)
  S4  control: leve iluminada vs Alta (luz parecida), para comprobar que la sonda detecta diferencias reales
Además, descriptores de color dentro de la máscara (fracción de píxeles marrones = posibles lesiones o raspón seco)
y una comparación con la luz normalizada. Ninguna foto externa interviene."""
import json, os, sys
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import W, CLASES, TAM  # noqa
from entrenar_cv import normalizar_luz_np  # noqa

OUT = W / "05_diagnostico"


def caracteristicas(X):
    import keras, tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"): tf.config.experimental.set_memory_growth(g, True)
    b = keras.applications.MobileNetV3Large(include_top=False, weights="imagenet", input_shape=(TAM, TAM, 3), pooling="avg")
    Xr = tf.image.resize(np.asarray(X, np.float32), [TAM, TAM])
    return b.predict(Xr, batch_size=32, verbose=0)


def sonda(F, y, g, tr_mask=None, te_mask=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score
    clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.05, max_iter=3000, class_weight="balanced"))
    if tr_mask is not None:
        m = clf().fit(F[tr_mask], y[tr_mask]); p = m.predict(F[te_mask])
        return dict(n_entreno=int(tr_mask.sum()), n_test=int(te_mask.sum()), acierto=float((p == y[te_mask]).mean()))
    pred = np.empty_like(y)
    for tr, te in LeaveOneGroupOut().split(F, y, g):
        if len(np.unique(y[tr])) < 2: pred[te] = -1; continue
        pred[te] = clf().fit(F[tr], y[tr]).predict(F[te])
    ok = pred >= 0
    r = dict(n=int(ok.sum()), tomas=int(len(np.unique(g))), exactitud_balanceada=float(balanced_accuracy_score(y[ok], pred[ok])))
    r["por_toma"] = {str(t): round(float((pred[g == t] == y[g == t]).mean()), 2) for t in np.unique(g)}
    return r


def main():
    import cv2
    d = np.load(W / "03_experimentos/cache/dataset.npz", allow_pickle=True)
    ilu = pd.read_csv(W / "00_auditoria/iluminacion_por_toma.csv").set_index("toma")
    toma, y = d["toma"], d["y"]
    oscura = np.array([ilu.brillo_mesa[t] <= 45 for t in toma])
    res = {}
    for nombre, X in (("original", d["R_v1"]), ("luz_normalizada", normalizar_luz_np(d["R_v1"]))):
        F = caracteristicas(X)
        L, S, A = y == 1, y == 2, y == 0
        r = {}
        s1 = (L | S) & oscura; r["S1_leve_vs_sano_misma_luz_oscura"] = sonda(F[s1], y[s1], toma[s1])
        s2 = L | S; r["S2_leve_vs_sano_todas"] = sonda(F[s2], y[s2], toma[s2])
        tr = (L & ~oscura) | S; te = L & oscura
        r["S3_como_C2_entrena_leve_iluminada_prueba_leve_oscura"] = sonda(F, y, toma, tr, te)
        s4 = (L & ~oscura) | A; r["S4_control_leve_iluminada_vs_alta"] = sonda(F[s4], y[s4], toma[s4])
        res[nombre] = r
        print(nombre, json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "por_toma"} for k, v in r.items()}, ensure_ascii=False), flush=True)
    # descriptores de color dentro de la máscara (en la foto original a 640x480, máscara v2)
    part = pd.read_csv(W / "01_particiones/particion_cv4.csv"); part = part[part.excluida.isna()].set_index("archivo")
    col = []
    for a in d["archivo"]:
        r = part.loc[a]; bgr = cv2.imread(r.ruta); m = cv2.imread(str(W / "02_mascaras/png2" / (Path(a).stem + ".png")), 0) > 0
        m = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0                 # sin el borde (mesa)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[m]
        H, Sat, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]; v_ref = np.median(V)
        marron = (H >= 5) & (H <= 25) & (Sat >= 50)
        oscuro_rel = V < .55 * v_ref                                                     # manchas más oscuras que la baya
        col.append(dict(archivo=a, toma=r.toma, clase=r.clase, oscura=bool(ilu.brillo_mesa[r.toma] <= 45),
                        frac_marron=float(marron.mean()), frac_oscuro_relativo=float(oscuro_rel.mean()),
                        tono_mediano=float(np.median(H)), saturacion_mediana=float(np.median(Sat))))
    c = pd.DataFrame(col); c.to_csv(OUT / "color_en_mascara.csv", index=False, encoding="utf-8-sig")
    tab = c.groupby(["clase", "oscura"])[["frac_marron", "frac_oscuro_relativo", "tono_mediano", "saturacion_mediana"]].median().round(4)
    print(tab.to_string())
    res["color_mediana_por_clase_y_luz"] = {f"{k[0]} | {'oscura' if k[1] else 'iluminada'}": v for k, v in tab.to_dict("index").items()}
    (OUT / "separabilidad.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
