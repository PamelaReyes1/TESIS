"""Alternativa B: variantes de la SEGMENTACION GrabCut con el MISMO modelo (sin reentrenar).

Todas conservan el formato de salida del entrenamiento: recorte con padding, mascara suavizada,
fondo gris 127 y letterbox 224 (encuadrar de FastAPI). Solo cambia como se obtiene la mascara.
Seleccion en grupos 'test', confirmacion en grupos 'reserva_manual' (evita elegir sobre el mismo conjunto).
Uso: python alternativa_b.py <carpeta_eval_anterior> <salida_nueva> [carpeta_fotos_reales]
"""
import csv, hashlib, json, os, sys, time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np

PREV, SALIDA = Path(sys.argv[1]), Path(sys.argv[2])
REALES = Path(sys.argv[3]) if len(sys.argv) > 3 else None
import os  # noqa: E402
SRV = Path(os.environ["UVAS_FASTAPI_DIR"])  # copia local de servicio-ia-uvas
sys.path.insert(0, str(SRV))
from app.preprocessing import encuadrar, encuadrar_mascara, procesar_imagen, rgb_from_path  # noqa: E402
MODELO = SRV / "models/modelo_ganador.keras"
CLASES = json.loads((SRV / "models/metadata_modelo_ganador.json").read_text(encoding="utf-8"))["clases"]
PESO = .75

# nombre: (lado_mascara, iteraciones, margen_rect, semilla)
VARIANTES = {
    "B0_actual_s0": (640, 5, .055, 0),
    "B0_actual_s1": (640, 5, .055, 1),
    "B1_mask320": (320, 5, .055, 0),
    "B2_mask320_3it": (320, 3, .055, 0),
    "B3_margen2": (640, 5, .02, 0),
    "B4_mask320_margen2": (320, 5, .02, 0),
}


def seg(rgb, lado, it, margen, semilla, tam=224, lado_compuesto=640):
    """Igual que FastAPI, pero la mascara puede calcularse a menor resolucion y aplicarse a 640."""
    import cv2
    cv2.setRNGSeed(semilla)
    h, w = rgb.shape[:2]
    f = min(1., lado_compuesto / max(h, w))
    cw, ch = max(32, int(round(w * f))), max(32, int(round(h * f)))
    comp = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_AREA)       # misma imagen que usa FastAPI
    fm = min(1., lado / max(h, w))
    sw, sh = max(32, int(round(w * fm))), max(32, int(round(h * fm)))
    mini = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    try:
        bx, by = max(2, int(sw * margen)), max(2, int(sh * margen))
        rect = (bx, by, sw - 2 * bx, sh - 2 * by)
        m = np.zeros((sh, sw), np.uint8)
        cv2.grabCut(cv2.cvtColor(mini, cv2.COLOR_RGB2BGR), m, rect, np.zeros((1, 65)), np.zeros((1, 65)), it, cv2.GC_INIT_WITH_RECT)
        b = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if (sw, sh) != (cw, ch):
            b = np.where(cv2.resize(b, (cw, ch), interpolation=cv2.INTER_LINEAR) >= 128, 255, 0).astype(np.uint8)
        k = max(3, int(min(cw, ch) * .012) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        b = cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, ker), cv2.MORPH_CLOSE, ker)
        num, et, st, _ = cv2.connectedComponentsWithStats(b, 8)
        if num < 2:
            raise ValueError("sin primer plano")
        mx = int(st[1:, cv2.CC_STAT_AREA].max())
        val = [i for i in range(1, num) if st[i, cv2.CC_STAT_AREA] >= max(30, .08 * mx)]
        limpio = np.isin(et, val).astype(np.uint8) * 255
        frac = float((limpio > 0).mean())
        if not (.04 <= frac <= .89):
            raise ValueError("mascara no confiable")
        yy, xx = np.where(limpio > 0)
        x1, x2, y1, y2 = int(xx.min()), int(xx.max()) + 1, int(yy.min()), int(yy.max()) + 1
        pad = max(3, int(.055 * max(x2 - x1, y2 - y1)))
        x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(cw, x2 + pad), min(ch, y2 + pad)
        s = cv2.GaussianBlur(limpio, (5, 5), 0).astype(np.float32) / 255.
        pp = (comp.astype(np.float32) * s[..., None] + 127 * (1 - s[..., None])).astype(np.uint8)
        return encuadrar(pp[y1:y2, x1:x2], tam), encuadrar_mascara(limpio[y1:y2, x1:x2], tam), "grabcut_ok", frac
    except (cv2.error, ValueError):
        return encuadrar(rgb, tam), encuadrar_mascara(np.ones((h, w), np.uint8), tam), "fallback_original", None


def trabajo(arg):
    import cv2
    cv2.setNumThreads(1)
    ruta = arg
    rgb = rgb_from_path(ruta)
    out = {}
    for v, p in VARIANTES.items():
        t = time.perf_counter()
        x, mk, est, fr = seg(rgb, *p)
        out[v] = (x, mk.astype(np.uint8), est, fr, time.perf_counter() - t)
    return out


def metr(y, p):
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    pr = [cm[i, i] / max(cm[:, i].sum(), 1) for i in range(3)]
    rc = [cm[i, i] / max(cm[i].sum(), 1) for i in range(3)]
    f1 = [2 * a * b / (a + b) if a + b else 0 for a, b in zip(pr, rc)]
    return {"n": int(len(y)), "accuracy": round(float(np.trace(cm) / max(cm.sum(), 1)), 4), "f1_macro": round(float(np.mean(f1)), 4),
            "errores": int(cm.sum() - np.trace(cm)), "matriz": cm.tolist()}


def main():
    SALIDA.mkdir(parents=True, exist_ok=False)
    h0 = hashlib.sha256(MODELO.read_bytes()).hexdigest()
    rutas = json.loads((PREV / "_rutas.json").read_text(encoding="utf-8"))
    tabla = {r["ruta_original"]: r for r in csv.DictReader(open(PREV / "tabla_fotografias.csv", encoding="utf-8-sig"))}
    y = np.array([CLASES.index(tabla[r]["clase_real"]) for r in rutas])
    part = np.array([tabla[r]["particion_grupo"] for r in rutas]); grp = np.array([tabla[r]["grupo"] for r in rutas])

    t0 = time.time()
    todas = rutas + ([str(p) for p in sorted(REALES.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}] if REALES else [])
    with Pool(int(os.environ.get("PROCESOS", "11"))) as pool:
        R = pool.map(trabajo, todas, chunksize=2)
    print(f"Segmentacion {len(VARIANTES)} variantes x {len(todas)} fotos: {time.time() - t0:.0f}s", flush=True)
    # 0) Comprobacion: B0 con semilla fija == procesar_imagen de FastAPI con la misma semilla.
    import cv2
    for r in rutas[:5]:
        rgb = rgb_from_path(r)
        cv2.setRNGSeed(0); a = procesar_imagen(rgb, 224, "grabcut")[0]
        b = seg(rgb, *VARIANTES["B0_actual_s0"])[0]
        assert np.array_equal(a, b), "B0 no reproduce FastAPI"
    print("B0 reproduce exactamente FastAPI (con semilla fija).", flush=True)


    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    modelo = tf.keras.models.load_model(str(MODELO), compile=False)
    n, nr = len(rutas), len(todas) - len(rutas)
    res = {"modelo_sha256": h0, "variantes": {k: dict(zip(["lado_mascara", "iteraciones", "margen_rect", "semilla"], v)) for k, v in VARIANTES.items()},
           "seleccion_test": {}, "confirmacion_reserva": {}, "total": {}, "por_grupo": {}, "estabilidad": {}, "reales_sin_etiqueta": {}}
    P, X, M = {}, {}, {}
    for v in VARIANTES:
        X[v] = np.stack([r[v][0] for r in R]).astype(np.float32); M[v] = np.stack([r[v][1] for r in R])
        p = modelo.predict(np.concatenate([X[v], X[v][:, :, ::-1]]), batch_size=32, verbose=0)
        P[v] = PESO * p[:len(todas)] + (1 - PESO) * p[len(todas):]          # = variante de produccion (TTA)
        P[v + "_sinTTA"] = p[:len(todas)]
        tt = np.array([r[v][4] for r in R])
        pe = P[v][:n].argmax(1)
        for nom, sel in (("seleccion_test", part == "test"), ("confirmacion_reserva", part == "reserva_manual"), ("total", np.ones(n, bool))):
            res[nom][v] = metr(y[sel], pe[sel])
        res["total"][v].update({"accuracy_sin_tta": metr(y, P[v + "_sinTTA"][:n].argmax(1))["accuracy"],
                                "fallbacks": int(sum(r[v][2] != "grabcut_ok" for r in R[:n])),
                                "t_mediana_s_bajo_carga": round(float(np.median(tt)), 3)})
        gs = sorted(set(grp))
        res["por_grupo"][v] = metr(np.array([y[grp == g][0] for g in gs]), np.array([P[v][:n][grp == g].mean(0).argmax() for g in gs]))
        if nr:
            pr = P[v][n:].argmax(1)
            res["reales_sin_etiqueta"][v] = dict(Counter(CLASES[k] for k in pr))
    a, b = P["B0_actual_s0"][:n].argmax(1), P["B0_actual_s1"][:n].argmax(1)
    res["estabilidad"]["cambio_prediccion_por_semilla_pct"] = round(float((a != b).mean() * 100), 2)
    res["estabilidad"]["cambio_max_prob_por_semilla_mediana"] = round(float(np.median(np.abs(P["B0_actual_s0"][:n] - P["B0_actual_s1"][:n]).max(1))), 4)
    iou = [(np.logical_and(m0, m1).sum() / max(np.logical_or(m0, m1).sum(), 1)) for m0, m1 in zip(M["B0_actual_s0"][:n], M["B0_actual_s1"][:n])]
    res["estabilidad"]["iou_mascara_s0_vs_s1_mediana"] = round(float(np.median(iou)), 4)
    for v in VARIANTES:
        if v.startswith("B0"):
            continue
        iou = [(np.logical_and(m0, m1).sum() / max(np.logical_or(m0, m1).sum(), 1)) for m0, m1 in zip(M["B0_actual_s0"], M[v])]
        res["estabilidad"][f"iou_mascara_vs_B0_{v}_mediana"] = round(float(np.median(iou)), 4)
        if nr:
            res["reales_sin_etiqueta"][f"coincide_con_B0_{v}_pct"] = round(float((P[v][n:].argmax(1) == P["B0_actual_s0"][n:].argmax(1)).mean() * 100), 1)

    # Tiempo SERIAL (1 nucleo, sin competencia) en 12 fotos ESP32 y 6 de movil, por variante.
    import cv2 as _c
    _c.setNumThreads(1)
    serie = rutas[::max(1, n // 12)][:12] + (todas[n:][:6] if nr else [])
    for v, prm in VARIANTES.items():
        ts = []
        for r in serie:
            rgb = rgb_from_path(r); t = time.perf_counter(); seg(rgb, *prm); ts.append(time.perf_counter() - t)
        res["total"][v]["t_serial_mediana_s"] = round(float(np.median(ts)), 3)
        res["total"][v]["t_serial_max_s"] = round(float(np.max(ts)), 3)

    with open(SALIDA / "tabla_alternativa_b.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["archivo", "clase_real", "particion_grupo", "grupo"] + [f"{s}_{v}" for v in VARIANTES for s in ("pred", "conf", "estado")])
        for i, r in enumerate(todas):
            fila = [Path(r).name, CLASES[y[i]] if i < n else "SIN ETIQUETA", part[i] if i < n else "real", grp[i] if i < n else ""]
            for v in VARIANTES:
                k = int(P[v][i].argmax()); fila += [CLASES[k], round(float(P[v][i, k]), 4), R[i][v][2]]
            w.writerow(fila)
    (SALIDA / "metricas_alternativa_b.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # Paneles: mascaras de todas las variantes para (a) fotos reales y (b) fotos donde las variantes discrepan.
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pred = {v: P[v].argmax(1) for v in VARIANTES}
    disc = [i for i in range(n) if len({pred[v][i] for v in VARIANTES}) > 1]
    for i in list(range(n, len(todas))) + disc[:40]:
        fig, ax = plt.subplots(2, len(VARIANTES), figsize=(3.1 * len(VARIANTES), 6.6))
        real = CLASES[y[i]] if i < n else "SIN ETIQUETA"
        fig.suptitle(f"{Path(todas[i]).name} | REAL: {real}", fontsize=11, fontweight="bold")
        for j, v in enumerate(VARIANTES):
            k = pred[v][i]
            ax[0, j].imshow(X[v][i].astype(np.uint8)); ax[0, j].set_title(f"{v}\n{CLASES[k]} {P[v][i, k]*100:.0f}%", fontsize=8,
                                                                       color=("green" if i < n and k == y[i] else "red" if i < n else "black"))
            ax[1, j].imshow(M[v][i], cmap="gray"); ax[1, j].set_title("mascara", fontsize=8)
            ax[0, j].axis("off"); ax[1, j].axis("off")
        d = SALIDA / "paneles" / ("reales_sin_etiqueta" if i >= n else "discrepan_entre_variantes"); d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{Path(todas[i]).stem}.png", dpi=70, bbox_inches="tight"); plt.close(fig)
    assert hashlib.sha256(MODELO.read_bytes()).hexdigest() == h0
    print(json.dumps({k: res[k] for k in ("seleccion_test", "confirmacion_reserva", "estabilidad")}, ensure_ascii=False))
    for v in VARIANTES:
        print(v, res["total"][v], res["por_grupo"][v]["accuracy"], res["reales_sin_etiqueta"].get(v))
    print({k: v for k, v in res["reales_sin_etiqueta"].items() if k.startswith("coincide")})


if __name__ == "__main__":
    main()
