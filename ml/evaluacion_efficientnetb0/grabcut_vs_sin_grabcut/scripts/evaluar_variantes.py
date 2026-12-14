"""Evaluación de EfficientNetB0 (producción) con y sin GrabCut, con y sin TTA.

- Solo LEE el modelo (SHA-256 verificado antes y después) y las fotos originales.
- Usa el preprocesamiento REAL de FastAPI (servicio-ia-uvas/app/preprocessing.py).
- Conjunto: imágenes cuyos grupos pHash pertenecen a test o reserva_manual
  (ningún grupo de estas imágenes se usó en train ni en validación).
- Escribe todo en una carpeta NUEVA (argumento 1). No toca Render, MariaDB ni originales.
"""
import csv, hashlib, json, os, re, shutil, sys, time
from collections import Counter, defaultdict
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SALIDA = Path(sys.argv[1])
import os  # noqa: E402
SRV = Path(os.environ["UVAS_FASTAPI_DIR"])  # copia local de servicio-ia-uvas
MODELO = SRV / "models/modelo_ganador.keras"
META = json.loads((SRV / "models/metadata_modelo_ganador.json").read_text(encoding="utf-8"))
AUD = Path(os.environ["UVAS_AUDITORIA_DIR"])  # particiones del EfficientNetB0
CLASES = META["clases"]                       # orden real del softmax
TAM = int(META["tamano_entrada"])
PESO = 0.75                                   # TTA_ORIGINAL_WEIGHT de FastAPI
VARIANTES = ["con_grabcut", "sin_grabcut", "con_grabcut_tta", "sin_grabcut_tta"]
LIMITE = int(os.environ.get("LIMITE", "0"))   # 0 = todas
sys.path.insert(0, str(SRV))
from app.preprocessing import encuadrar, procesar_imagen, rgb_from_path  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def leer(nombre):
    with open(AUD / nombre, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fecha(ruta):
    m = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})", ruta)
    return datetime.strptime(m.group(1) + m.group(2), "%Y-%m-%d%H-%M-%S") if m else None


def conjunto():
    part = leer("particiones.csv")
    g2p = {p["grupo"]: p["particion"] for p in part}
    img_g = {d["ruta_original"]: d["grupo"] for d in leer("duplicados_potenciales.csv")}
    for p in part:
        img_g.setdefault(p["ruta_original"], p["grupo"])
    inv = {r["ruta_original"]: r for r in leer("inventario_original.csv")}
    filas, train_t = [], defaultdict(list)
    for ruta, r in inv.items():
        g = img_g.get(ruta)
        parte = g2p.get(g)
        if parte == "train" and fecha(ruta):
            train_t[r["clase"]].append(fecha(ruta))
        if parte in ("test", "reserva_manual"):
            filas.append({"ruta": ruta, "clase_real": r["clase"], "grupo": g, "particion_grupo": parte,
                          "brillo_inventario": float(r["brillo_promedio"]),
                          "nitidez_inventario": float(r["desenfoque_var_laplaciano"])})
    # Distancia temporal a la foto de ENTRENAMIENTO más cercana (misma clase / cualquiera).
    todas = sorted(t for v in train_t.values() for t in v)
    for f in filas:
        t = fecha(f["ruta"])
        f["min_seg_a_train_misma_clase"] = min(abs((t - x).total_seconds()) for x in train_t[f["clase_real"]]) if t else None
        f["min_seg_a_train_cualquiera"] = min(abs((t - x).total_seconds()) for x in todas) if t else None
    filas.sort(key=lambda x: x["ruta"])
    return filas


def preprocesar(f):
    import cv2
    cv2.setNumThreads(1)
    rgb = rgb_from_path(f["ruta"])
    t = time.perf_counter()
    gc, mask, diag = procesar_imagen(rgb, TAM, "grabcut")
    t_gc = time.perf_counter() - t
    t = time.perf_counter()
    sg = encuadrar(rgb, TAM)
    t_sg = time.perf_counter() - t
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    return {"gc": gc, "sg": sg, "mask": mask.astype(np.uint8), "t_gc": t_gc, "t_sg": t_sg,
            "estado_grabcut": diag["estado"], "fraccion_primer_plano": diag.get("fraccion_primer_plano"),
            "brillo_v": float(v.mean()), "zonas_oscuras_pct": float(((v < 75) & (s > 45)).mean() * 100),
            "reflejos_pct": float(((v > 240) & (s < 40)).mean() * 100),
            "ancho": rgb.shape[1], "alto": rgb.shape[0]}


def metricas(y, p, n):
    cm = np.zeros((n, n), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    prec = [cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0.0 for i in range(n)]
    rec = [cm[i, i] / cm[i].sum() if cm[i].sum() else 0.0 for i in range(n)]
    f1 = [2 * a * b / (a + b) if a + b else 0.0 for a, b in zip(prec, rec)]
    return {"n": int(len(y)), "accuracy": float(np.trace(cm) / cm.sum()),
            "precision_macro": float(np.mean(prec)), "recall_macro": float(np.mean(rec)),
            "f1_macro": float(np.mean(f1)), "balanced_accuracy": float(np.mean(rec)),
            "errores": int(cm.sum() - np.trace(cm)), "matriz": cm.tolist(),
            "por_clase": {CLASES[i]: {"precision": prec[i], "recall": rec[i], "f1": f1[i], "soporte": int(cm[i].sum())}
                          for i in range(n)}}


def ece(conf, ok, bins=10):
    conf, ok = np.asarray(conf), np.asarray(ok, float)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return float(e)


def main():
    SALIDA.mkdir(parents=True, exist_ok=False)
    h0 = sha(MODELO)
    filas = conjunto()
    if LIMITE:
        filas = filas[::max(1, len(filas) // LIMITE)][:LIMITE]
    print(f"Imagenes de evaluacion: {len(filas)} | grupos: {len({f['grupo'] for f in filas})} "
          f"| clases: {dict(Counter(f['clase_real'] for f in filas))}", flush=True)

    t0 = time.time()
    with Pool(int(os.environ.get("PROCESOS", "10"))) as pool:
        pre = pool.map(preprocesar, filas, chunksize=4)
    print(f"Preprocesamiento (GrabCut en paralelo): {time.time() - t0:.0f}s", flush=True)

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    modelo = tf.keras.models.load_model(str(MODELO), compile=False)
    gpu = bool(tf.config.list_physical_devices("GPU"))

    gc = np.stack([p["gc"] for p in pre]).astype(np.float32)
    sg = np.stack([p["sg"] for p in pre]).astype(np.float32)
    lote = np.concatenate([gc, gc[:, :, ::-1], sg, sg[:, :, ::-1]])
    probs = modelo.predict(lote, batch_size=32, verbose=0)
    n = len(filas)
    p_gc, p_gcf, p_sg, p_sgf = probs[:n], probs[n:2 * n], probs[2 * n:3 * n], probs[3 * n:]
    P = {"con_grabcut": p_gc, "sin_grabcut": p_sg,
         "con_grabcut_tta": PESO * p_gc + (1 - PESO) * p_gcf,
         "sin_grabcut_tta": PESO * p_sg + (1 - PESO) * p_sgf}

    # Latencia por fotografía, como FastAPI: lote 1, CPU, una llamada por entrada.
    lat = {}
    with tf.device("/CPU:0"):
        x1 = gc[:1]
        for _ in range(3):
            modelo(x1, training=False)
        ts = []
        for i in range(min(20, n)):
            t = time.perf_counter(); modelo(gc[i:i + 1], training=False).numpy(); ts.append(time.perf_counter() - t)
        lat["inferencia_cpu_1_pasada_s"] = float(np.median(ts))
    t_gc = np.array([p["t_gc"] for p in pre]); t_sg = np.array([p["t_sg"] for p in pre])
    tiempos = {
        "con_grabcut": float(np.median(t_gc) + lat["inferencia_cpu_1_pasada_s"]),
        "sin_grabcut": float(np.median(t_sg) + lat["inferencia_cpu_1_pasada_s"]),
        "con_grabcut_tta": float(np.median(t_gc) + 2 * lat["inferencia_cpu_1_pasada_s"]),
        "sin_grabcut_tta": float(np.median(t_sg) + 2 * lat["inferencia_cpu_1_pasada_s"]),
    }

    y = np.array([CLASES.index(f["clase_real"]) for f in filas])
    grupos = sorted({f["grupo"] for f in filas})
    res = {"conjunto": {"imagenes": n, "grupos": len(grupos), "por_clase": dict(Counter(f["clase_real"] for f in filas)),
                        "por_particion_de_grupo": dict(Counter(f["particion_grupo"] for f in filas))},
           "modelo": {"ruta": str(MODELO), "sha256": h0, "clases": CLASES, "gpu_usada_en_lote": gpu},
           "tiempos_mediana_s": {**tiempos, **lat, "grabcut_mediana_s_1_nucleo": float(np.median(t_gc)),
                                 "grabcut_p95_s": float(np.percentile(t_gc, 95)), "letterbox_mediana_s": float(np.median(t_sg))},
           "por_imagen": {}, "por_grupo": {}, "calibracion": {}, "estado_grabcut": dict(Counter(p["estado_grabcut"] for p in pre))}
    rng = np.random.default_rng(42)
    gidx = defaultdict(list)
    for i, f in enumerate(filas):
        gidx[f["grupo"]].append(i)
    for v in VARIANTES:
        pred = P[v].argmax(1)
        res["por_imagen"][v] = metricas(y, pred, len(CLASES))
        conf = P[v].max(1); ok = pred == y
        res["calibracion"][v] = {"ece_10bins": ece(conf, ok), "confianza_media": float(conf.mean()),
                                 "confianza_media_aciertos": float(conf[ok].mean()) if ok.any() else None,
                                 "confianza_media_errores": float(conf[~ok].mean()) if (~ok).any() else None,
                                 "errores_con_confianza_>=0.90": int(((~ok) & (conf >= .9)).sum()),
                                 "errores_con_confianza_>=0.80": int(((~ok) & (conf >= .8)).sum())}
        # Nivel grupo: media de probabilidades de las fotos de cada grupo (n efectivo independiente).
        yg = np.array([y[gidx[g][0]] for g in grupos])
        pg = np.array([P[v][gidx[g]].mean(0).argmax() for g in grupos])
        res["por_grupo"][v] = metricas(yg, pg, len(CLASES))
        # IC 95 % por bootstrap de GRUPOS (re-muestreo de grupos, no de fotos).
        accs, f1s = [], []
        for _ in range(2000):
            gs = rng.choice(len(grupos), len(grupos), replace=True)
            ii = np.concatenate([gidx[grupos[k]] for k in gs])
            m = metricas(y[ii], pred[ii], len(CLASES))
            accs.append(m["accuracy"]); f1s.append(m["f1_macro"])
        res["por_imagen"][v]["ic95_accuracy_bootstrap_grupos"] = [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]
        res["por_imagen"][v]["ic95_f1_macro_bootstrap_grupos"] = [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]
    # Diferencia pareada sin_grabcut - con_grabcut (bootstrap de grupos).
    dif = []
    a, b = P["sin_grabcut"].argmax(1) == y, P["con_grabcut"].argmax(1) == y
    for _ in range(2000):
        gs = rng.choice(len(grupos), len(grupos), replace=True)
        ii = np.concatenate([gidx[grupos[k]] for k in gs])
        dif.append(a[ii].mean() - b[ii].mean())
    res["diferencia_accuracy_sin_menos_con_grabcut"] = {"observada": float(a.mean() - b.mean()),
                                                         "ic95": [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))],
                                                         "solo_acierta_sin_grabcut": int((a & ~b).sum()),
                                                         "solo_acierta_con_grabcut": int((b & ~a).sum()),
                                                         "aciertan_ambas": int((a & b).sum()), "fallan_ambas": int((~a & ~b).sum())}

    # Tabla por fotografía
    tabla = SALIDA / "tabla_fotografias.csv"
    with open(tabla, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        cab = ["archivo", "ruta_original", "clase_real", "grupo", "particion_grupo"]
        for v in VARIANTES:
            cab += [f"pred_{v}", f"conf_{v}", f"acierto_{v}"] + [f"p_{v}_{c}" for c in CLASES]
        cab += ["mismo_resultado_gc_vs_sg", "tta_cambia_gc", "tta_cambia_sg", "estado_grabcut", "fraccion_primer_plano",
                "t_grabcut_s", "t_letterbox_s", "brillo_v", "zonas_oscuras_pct", "reflejos_pct", "nitidez_inventario",
                "min_seg_a_train_misma_clase", "min_seg_a_train_cualquiera"]
        w.writerow(cab)
        for i, f in enumerate(filas):
            fila = [Path(f["ruta"]).name, f["ruta"], f["clase_real"], f["grupo"], f["particion_grupo"]]
            for v in VARIANTES:
                k = int(P[v][i].argmax())
                fila += [CLASES[k], round(float(P[v][i, k]), 4), k == y[i]] + [round(float(x), 4) for x in P[v][i]]
            fila += [P["con_grabcut"][i].argmax() == P["sin_grabcut"][i].argmax(),
                     P["con_grabcut"][i].argmax() != P["con_grabcut_tta"][i].argmax(),
                     P["sin_grabcut"][i].argmax() != P["sin_grabcut_tta"][i].argmax(),
                     pre[i]["estado_grabcut"], pre[i]["fraccion_primer_plano"], round(pre[i]["t_gc"], 3), round(pre[i]["t_sg"], 4),
                     round(pre[i]["brillo_v"], 1), round(pre[i]["zonas_oscuras_pct"], 2), round(pre[i]["reflejos_pct"], 2),
                     f["nitidez_inventario"], f["min_seg_a_train_misma_clase"], f["min_seg_a_train_cualquiera"]]
            w.writerow(fila)

    # Condiciones de imagen: aciertos vs errores (sin GrabCut)
    ok_sg = P["sin_grabcut"].argmax(1) == y
    cond = {}
    for k in ("brillo_v", "zonas_oscuras_pct", "reflejos_pct"):
        vals = np.array([p[k] for p in pre])
        cond[k] = {"mediana_aciertos": float(np.median(vals[ok_sg])) if ok_sg.any() else None,
                   "mediana_errores": float(np.median(vals[~ok_sg])) if (~ok_sg).any() else None}
    nit = np.array([f["nitidez_inventario"] for f in filas])
    cond["nitidez_laplaciana"] = {"mediana_aciertos": float(np.median(nit[ok_sg])), "mediana_errores": float(np.median(nit[~ok_sg])) if (~ok_sg).any() else None}
    tmin = np.array([f["min_seg_a_train_misma_clase"] or np.nan for f in filas], float)
    cond["min_seg_a_foto_train_misma_clase"] = {"mediana_aciertos": float(np.nanmedian(tmin[ok_sg])),
                                                 "mediana_errores": float(np.nanmedian(tmin[~ok_sg])) if (~ok_sg).any() else None,
                                                 "pct_fotos_a_menos_de_5_min_de_una_de_train": float(np.nanmean(tmin < 300) * 100)}
    fpp = np.array([p["fraccion_primer_plano"] if p["fraccion_primer_plano"] is not None else np.nan for p in pre], float)
    ok_gc = P["con_grabcut"].argmax(1) == y
    cond["grabcut_fraccion_primer_plano"] = {"mediana_aciertos_gc": float(np.nanmedian(fpp[ok_gc])),
                                             "mediana_errores_gc": float(np.nanmedian(fpp[~ok_gc])) if (~ok_gc).any() else None}
    res["condiciones_sin_grabcut"] = cond
    (SALIDA / "metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(SALIDA / "_cache_entradas.npz", gc=gc.astype(np.uint8), sg=sg.astype(np.uint8),
                        mask=np.stack([p["mask"] for p in pre]), y=y, **{f"p_{k}": v for k, v in P.items()})
    with open(SALIDA / "_rutas.json", "w", encoding="utf-8") as fh:
        json.dump([f["ruta"] for f in filas], fh)

    # Carpeta de errores: COPIAS de los originales, organizadas por variante y confusión.
    for v in ("sin_grabcut", "con_grabcut"):
        pred = P[v].argmax(1)
        for i in np.where(pred != y)[0]:
            d = SALIDA / "errores" / v / f"real_{CLASES[y[i]]}__predicho_{CLASES[pred[i]]}".replace(" ", "_")
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(filas[i]["ruta"], d / f"conf{P[v][i, pred[i]]:.2f}_{Path(filas[i]['ruta']).name}")
    assert sha(MODELO) == h0, "EL MODELO CAMBIO"
    print("OK. Modelo intacto. Resultados en", SALIDA)
    for v in VARIANTES:
        m = res["por_imagen"][v]; g = res["por_grupo"][v]
        print(f"{v:16s} img acc={m['accuracy']:.3f} f1={m['f1_macro']:.3f} err={m['errores']} | grupo acc={g['accuracy']:.3f} f1={g['f1_macro']:.3f} | t={tiempos[v]:.2f}s")


if __name__ == "__main__":
    main()
