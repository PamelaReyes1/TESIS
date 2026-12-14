"""Evaluación de cada experimento de validación cruzada con sus 4 modelos de pliegue, siempre sobre el pliegue
de prueba (fotos que ese modelo no vio). Escribe metricas.json por experimento y una tabla comparativa.

C1 F1 macro fuera de pliegue (IC 95 % por bootstrap de tomas)
C2 luz equiparada: leve a oscuras (L_T013-T017) frente a Sano con mesa igual de oscura (brillo_mesa <= 45)
C3 sustitución de fondo: 8 fondos (gris, negro, blanco, las 3 mesas vacías, 2 sintéticos); estabilidad y
   'sigue al donante' (predice la clase de la mesa pegada)
C4 re-iluminación: se impone a la foto la media RGB de cada clase; estabilidad de la predicción
C5 Grad-CAM: fracción de la atribución positiva dentro de la máscara del racimo
+ solo fondo (racimo borrado por inpainting), calibración (ECE, Brier), matriz de confusión.
Uso: python evaluar_cv.py E1_mnv3_O E2_mnv3_R ...   (CUDA_VISIBLE_DEVICES=-1 para no competir con la GPU)
"""
import json, os, sys
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import W, CLASES, TAM, GRIS, letterbox, mascara_suave  # noqa: E402

RNG = np.random.default_rng(0)


def metricas(y, p, grupos=None, n_boot=1000):
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
    yp = p.argmax(1)
    pr, rc, f1, sp = precision_recall_fscore_support(y, yp, labels=[0, 1, 2], zero_division=0)
    oh = np.eye(3)[y]; conf = p.max(1); ok = yp == y
    bins = np.linspace(0, 1, 11); ece = 0.
    for a, b in zip(bins[:-1], bins[1:]):
        s = (conf > a) & (conf <= b)
        if s.any(): ece += s.mean() * abs(ok[s].mean() - conf[s].mean())
    r = dict(n=int(len(y)), accuracy=float(accuracy_score(y, yp)), f1_macro=float(f1_score(y, yp, average="macro", labels=[0, 1, 2], zero_division=0)),
             por_clase={c: dict(precision=float(pr[i]), recall=float(rc[i]), f1=float(f1[i]), n=int(sp[i])) for i, c in enumerate(CLASES)},
             matriz_confusion=confusion_matrix(y, yp, labels=[0, 1, 2]).tolist(), ece=float(ece),
             brier=float(((p - oh) ** 2).sum(1).mean()), confianza_media=float(conf.mean()),
             confianza_media_errores=float(conf[~ok].mean()) if (~ok).any() else None)
    if grupos is not None:
        g = np.asarray(grupos); u = np.unique(g); idx = {k: np.where(g == k)[0] for k in u}
        acc, f1b = [], []
        for _ in range(n_boot):
            s = np.concatenate([idx[k] for k in RNG.choice(u, len(u), replace=True)])
            acc.append(accuracy_score(y[s], yp[s])); f1b.append(f1_score(y[s], yp[s], average="macro", labels=[0, 1, 2], zero_division=0))
        r["ic95_accuracy"] = [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))]
        r["ic95_f1_macro"] = [float(np.percentile(f1b, 2.5)), float(np.percentile(f1b, 97.5))]
    return r


def pred(modelo, X, lote=64):
    import tensorflow as tf
    X = tf.image.resize(np.asarray(X, np.float32), [TAM, TAM]).numpy()
    return modelo.predict(X, batch_size=lote, verbose=0)


def fondos_prueba(entrada):
    """8 fondos fijos a 256 px. Mesas: recorte central (R/N) o mesa completa (O)."""
    import cv2
    mesas = {}
    for c in CLASES:
        m = cv2.cvtColor(cv2.imread(str(W / "02_mascaras/fondos" / f"mesa_vacia_{c.replace(' ', '_')}.jpg")), cv2.COLOR_BGR2RGB)
        h, w = m.shape[:2]
        mesas[c] = letterbox(m) if entrada == "O" else cv2.resize(m[h // 2 - 160:h // 2 + 160, w // 2 - 160:w // 2 + 160], (256, 256))
    banco = np.load(W / "03_experimentos/cache/banco_fondos.npz")["banco"]
    F = {"gris": np.full((256, 256, 3), GRIS, np.uint8), "negro": np.full((256, 256, 3), 25, np.uint8),
         "blanco": np.full((256, 256, 3), 225, np.uint8), **{f"mesa_{c}": v for c, v in mesas.items()},
         "sintetico_1": banco[95], "sintetico_2": banco[110]}
    return F


def entradas_evaluacion(d, entrada, sel):
    """Imagen evaluada (máscara v1) + imagen base para recomponer + máscara suave, todo a 256."""
    import cv2
    if entrada == "O":
        base = d["O_v1"][sel]; ms = []
        for a in d["archivo"][sel]:
            m = cv2.imread(str(W / "02_mascaras/png" / (Path(a).stem + ".png")), 0)
            ms.append(letterbox(mascara_suave(m), fondo=0))
        return d["O_v1"][sel], base, np.stack(ms)
    return d[f"{entrada}_v1"][sel], d["R_v1"][sel], d["M_v1"][sel]


def componer(base, m, fondo):
    a = m.astype(np.float32)[..., None] / 255.
    return (base.astype(np.float32) * a + fondo.astype(np.float32) * (1 - a)).astype(np.uint8)


def gradcam_dentro(modelo, X, M):
    """Fracción de la atribución Grad-CAM positiva (clase predicha) que cae dentro de la máscara."""
    import tensorflow as tf
    base = next(l for l in modelo.layers if hasattr(l, "layers") and len(l.layers) > 20)
    i = modelo.layers.index(base)
    pre = modelo.layers[1:i]; cabeza = modelo.layers[i + 1:]
    out = []
    for k in range(0, len(X), 16):
        x = tf.image.resize(np.asarray(X[k:k + 16], np.float32), [TAM, TAM])
        with tf.GradientTape() as t:
            h = x
            for l in pre: h = l(h)
            f = base(h, training=False); t.watch(f); z = f
            for l in cabeza: z = l(z, training=False)
            s = tf.reduce_sum(z * tf.one_hot(tf.argmax(z, 1), 3), 1)
        g = t.gradient(s, f); w_ = tf.reduce_mean(g, (1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(w_ * f, -1)).numpy()
        for c, m in zip(cam, M[k:k + 16]):
            import cv2
            c = cv2.resize(c, (TAM, TAM)); mm = cv2.resize(m, (TAM, TAM)) > 127
            out.append(float(c[mm].sum() / max(c.sum(), 1e-9)))
    return np.array(out)


def evaluar(nombre):
    import keras, cv2
    car = W / "03_experimentos/cv" / nombre
    cfg = json.loads((car / "configuracion.json").read_text(encoding="utf-8"))["args"]
    ent = cfg["entrada"]
    oof = pd.read_csv(car / "predicciones_fuera_de_pliegue.csv")
    d = dict(np.load(W / "03_experimentos/cache/dataset.npz", allow_pickle=True))
    ilu = pd.read_csv(W / "00_auditoria/iluminacion_por_toma.csv").set_index("toma")
    if cfg.get("particion", "particion_cv4") != "particion_cv4":
        mp = pd.read_csv(W / "01_particiones" / f"{cfg['particion']}.csv").set_index("archivo").pliegue
        d["pliegue"] = np.array([int(mp[x]) for x in d["archivo"]])
    if cfg.get("normalizar_luz"):
        from entrenar_cv import normalizar_luz_np
        for k in ("O_v1", "R_v1", "N_v1"): d[k] = normalizar_luz_np(d[k])
    y = oof.clase_real.map(CLASES.index).values; P = oof[[f"p_{c}" for c in CLASES]].values
    res = dict(experimento=nombre, configuracion=cfg, C1_fuera_de_pliegue=metricas(y, P, oof.toma.values))
    res["por_pliegue"] = {int(k): metricas(y[g.index], P[g.index]) for k, g in oof.groupby("pliegue")}
    # C2 luz equiparada
    oscuras_leve = [t for t in ilu.index if t.startswith("L_") and ilu.brillo_mesa[t] <= 45]
    oscuras_sano = [t for t in ilu.index if t.startswith("S_") and ilu.brillo_mesa[t] <= 45]
    s = oof.toma.isin(oscuras_leve + oscuras_sano).values
    yp = P.argmax(1)
    rl = float((yp[s & (y == 1)] == 1).mean()); rs = float((yp[s & (y == 2)] == 2).mean())
    res["C2_luz_equiparada"] = dict(tomas_leve=oscuras_leve, tomas_sano=oscuras_sano, n_leve=int((s & (y == 1)).sum()),
                                    n_sano=int((s & (y == 2)).sum()), recall_leve=rl, recall_sano=rs,
                                    exactitud_balanceada=(rl + rs) / 2,
                                    leve_oscura_predicha=dict(zip(CLASES, np.bincount(yp[s & (y == 1)], minlength=3).tolist())))
    # C3/C4/C5 y solo fondo, con el modelo de cada pliegue sobre su pliegue de prueba
    F = fondos_prueba(ent)
    medias_clase = [d[f"{ent}_v1"][d["y"] == c].reshape(-1, 3).mean(0) for c in range(3)]
    est_f, donante, est_l, cam, fondo_solo = [], [], [], [], []
    for k in sorted(oof.pliegue.unique()):
        keras.backend.clear_session()
        modelo = keras.models.load_model(car / f"pliegue_{k}" / "modelo_pliegue.keras", compile=False)
        sel = np.where(d["pliegue"] == k)[0]
        X, base, M = entradas_evaluacion(d, ent, sel); yk = d["y"][sel]
        p0 = pred(modelo, X).argmax(1)
        PF = {n: pred(modelo, componer(base, M, f)).argmax(1) for n, f in F.items()}
        todas = np.stack(list(PF.values()), 1)
        est_f.append((todas == todas[:, :1]).all(1))
        for c in range(3):
            otro = yk != c
            if otro.any():
                donante.append(((PF[f"mesa_{CLASES[c]}"][otro] == c) & (p0[otro] != c)).astype(float))
        rel = []
        for c in range(3):
            g = medias_clase[c] / np.maximum(X.reshape(len(X), -1, 3).mean(1), 1)
            rel.append(pred(modelo, np.clip(X.astype(np.float32) * g[:, None, None, :], 0, 255).astype(np.uint8)).argmax(1))
        rel = np.stack(rel, 1); est_l.append((rel == p0[:, None]).all(1))
        sub = RNG.choice(len(X), min(120, len(X)), replace=False)
        cam.append(gradcam_dentro(modelo, X[sub], M[sub]))
        inp = np.stack([cv2.inpaint(x, (cv2.dilate(m, np.ones((15, 15), np.uint8)) > 60).astype(np.uint8), 7, cv2.INPAINT_TELEA)
                        for x, m in zip(base[sub[:60]], M[sub[:60]])])
        if ent == "N":
            inp = np.full_like(inp, GRIS)
        fondo_solo.append(pred(modelo, inp))
    fs = np.concatenate(fondo_solo)
    res["C3_fondo"] = dict(estabilidad_8_fondos=float(np.concatenate(est_f).mean()), sigue_al_donante=float(np.concatenate(donante).mean()),
                           fondos=list(F))
    res["C4_reiluminacion_estable"] = float(np.concatenate(est_l).mean())
    c5 = np.concatenate(cam); res["C5_gradcam_dentro_racimo"] = dict(media=float(c5.mean()), mediana=float(np.median(c5)), frac_ge_0_7=float((c5 >= .7).mean()))
    res["solo_fondo"] = dict(confianza_media=float(fs.max(1).mean()), clases=dict(zip(CLASES, np.bincount(fs.argmax(1), minlength=3).tolist())))
    (car / "metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    c1 = res["C1_fuera_de_pliegue"]
    return dict(experimento=nombre, arq=cfg["arq"], entrada=ent, fondo=cfg["fondo"], luz=cfg.get("normalizar_luz", False),
                accuracy=round(c1["accuracy"], 3), f1_macro=round(c1["f1_macro"], 3), ic95_f1=[round(v, 3) for v in c1["ic95_f1_macro"]],
                recall_alta=round(c1["por_clase"][CLASES[0]]["recall"], 3), recall_leve=round(c1["por_clase"][CLASES[1]]["recall"], 3),
                recall_sano=round(c1["por_clase"][CLASES[2]]["recall"], 3), ece=round(c1["ece"], 3),
                C2_luz=round(res["C2_luz_equiparada"]["exactitud_balanceada"], 3),
                C3_estab=round(res["C3_fondo"]["estabilidad_8_fondos"], 3), C3_donante=round(res["C3_fondo"]["sigue_al_donante"], 3),
                C4_luz_estab=round(res["C4_reiluminacion_estable"], 3), C5_cam=round(res["C5_gradcam_dentro_racimo"]["media"], 3),
                solo_fondo_conf=round(res["solo_fondo"]["confianza_media"], 3),
                f1_por_pliegue=[round(res["por_pliegue"][k]["f1_macro"], 3) for k in sorted(res["por_pliegue"])])


if __name__ == "__main__":
    filas = []
    for n in sys.argv[1:]:
        r = evaluar(n); filas.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
    t = W / "04_evaluacion/tabla_comparacion_cv.csv"; t.parent.mkdir(exist_ok=True)
    prev = pd.read_csv(t) if t.exists() else pd.DataFrame()
    nuevo = pd.DataFrame(filas)
    if len(prev): prev = prev[~prev.experimento.isin(nuevo.experimento)]
    pd.concat([prev, nuevo]).to_csv(t, index=False, encoding="utf-8-sig")
