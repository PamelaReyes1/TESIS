"""Evaluación del modelo FINAL (entrenado con las 1217 fotos):
1. Conjunto externo (70 fotos, etiquetas provisionales): UNA sola vez; el acceso queda registrado y una segunda
   ejecución con el mismo modelo se rechaza salvo --repetir (que también queda registrado).
2. Tiempo por imagen (máscara + modelo) en CPU y en GPU.
3. Paneles: original, entrada exacta del modelo, Grad-CAM, clase predicha y sus tres probabilidades.
Uso: python evaluar_final.py <carpeta del modelo final> [--repetir]"""
import hashlib, json, os, sys, time
from datetime import datetime
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from comun_nuevo import W, CLASES, TAM  # noqa: E402
from evaluar_cv import metricas, pred  # noqa: E402


def gradcam_mapas(modelo, X):
    import tensorflow as tf, cv2
    base = next(l for l in modelo.layers if hasattr(l, "layers") and len(l.layers) > 20)
    i = modelo.layers.index(base); pre = modelo.layers[1:i]; cabeza = modelo.layers[i + 1:]
    x = tf.image.resize(np.asarray(X, np.float32), [TAM, TAM])
    with tf.GradientTape() as t:
        h = x
        for l in pre: h = l(h)
        f = base(h, training=False); t.watch(f); z = f
        for l in cabeza: z = l(z, training=False)
        s = tf.reduce_sum(z * tf.one_hot(tf.argmax(z, 1), 3), 1)
    g = t.gradient(s, f); cam = tf.nn.relu(tf.reduce_sum(tf.reduce_mean(g, (1, 2), keepdims=True) * f, -1)).numpy()
    return [cv2.resize(c / max(c.max(), 1e-9), (TAM, TAM)) for c in cam]


def panel(orig_ruta, x, cam, p, real, destino):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, cv2
    o = cv2.cvtColor(cv2.imread(str(orig_ruta)), cv2.COLOR_BGR2RGB)
    xi = cv2.resize(np.asarray(x, np.uint8), (TAM, TAM))
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
    ax[0].imshow(o); ax[0].set_title(f"original | real: {real}", fontsize=8)
    ax[1].imshow(xi); ax[1].set_title("entrada exacta del modelo", fontsize=8)
    ax[2].imshow(xi); ax[2].imshow(cam, cmap="jet", alpha=.45); ax[2].set_title("Grad-CAM (clase predicha)", fontsize=8)
    for a in ax: a.axis("off")
    k = int(p.argmax())
    fig.suptitle(f"Predicción: {CLASES[k]} {p[k]:.1%}{'  (confianza baja)' if p[k] < .6 else ''}   |   "
                 + "  ".join(f"{c}: {v:.1%}" for c, v in zip(CLASES, p)), fontsize=9,
                 color="black" if CLASES[k] == real else "red")
    fig.savefig(destino, dpi=80, bbox_inches="tight"); plt.close(fig)


def tiempos(ruta_modelo, entrada, rutas, dispositivo):
    import tensorflow as tf, keras
    from predecir_nuevo import preparar
    with tf.device(dispositivo):
        m = keras.models.load_model(ruta_modelo, compile=False)
        x, _, _ = preparar(rutas[0], entrada); m.predict(x[None].astype(np.float32), verbose=0)       # calentamiento
        tm, ti = [], []
        for r in rutas:
            x, _, t = preparar(r, entrada); tm.append(t)
            t0 = time.perf_counter(); m.predict(x[None].astype(np.float32), verbose=0); ti.append(time.perf_counter() - t0)
    return dict(dispositivo=dispositivo, n=len(rutas), mascara_ms_mediana=round(1000 * float(np.median(tm)), 1),
                modelo_ms_mediana=round(1000 * float(np.median(ti)), 1), modelo_ms_p90=round(1000 * float(np.percentile(ti, 90)), 1))


def main():
    import keras
    car = Path(sys.argv[1]); cfg_all = json.loads((car / "configuracion.json").read_text(encoding="utf-8"))
    cfg = cfg_all["args"]; ruta = car / cfg_all["modelo"]; h = hashlib.sha256(ruta.read_bytes()).hexdigest()
    out = W / "04_evaluacion/final" / car.name; (out / "paneles_externo").mkdir(parents=True, exist_ok=True)
    reg = W / "01_particiones/REGISTRO_ACCESOS_EXTERNO.jsonl"
    previos = [json.loads(l) for l in reg.read_text(encoding="utf-8").splitlines()] if reg.exists() else []
    if any(p["sha256_modelo"] == h for p in previos) and "--repetir" not in sys.argv:
        raise SystemExit("Este modelo ya se evaluó en el conjunto externo. Use --repetir solo si hay un motivo (queda registrado).")
    with open(reg, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(fecha=datetime.now().isoformat(timespec="seconds"), modelo=ruta.name, sha256_modelo=h,
                                accesos_previos_de_cualquier_modelo=len(previos), uso="informe final; no se ajusta nada con este resultado"),
                           ensure_ascii=False) + "\n")
    modelo = keras.models.load_model(ruta, compile=False)
    e = np.load(W / "03_experimentos/cache/externo.npz", allow_pickle=True)
    ext = pd.read_csv(W / "01_particiones/conjunto_externo.csv"); ext = ext[ext.incluida].reset_index(drop=True)
    X = e[f"{cfg['entrada']}_v1"]
    if cfg.get("normalizar_luz"):
        from entrenar_cv import normalizar_luz_np
        X = normalizar_luz_np(X)
    P = pred(modelo, X); y = e["y"]
    res = dict(modelo=ruta.name, sha256_modelo=h, externo=metricas(y, P, e["grupo"]))
    filas = []
    cams = []
    for k in range(0, len(X), 16): cams += gradcam_mapas(modelo, X[k:k + 16])
    for i, r in ext.iterrows():
        k = int(P[i].argmax())
        filas.append(dict(image_id=r.image_id, ruta=r.ruta, clase_real=r.clase, clase_predicha=CLASES[k], confianza=float(P[i, k]),
                          acierto=CLASES[k] == r.clase, **{f"p_{c}": float(v) for c, v in zip(CLASES, P[i])}))
        panel(r.ruta, X[i], cams[i], P[i], r.clase, out / "paneles_externo" / f"{'OK' if CLASES[k] == r.clase else 'ERROR'}_{r.image_id[:60]}.png")
    pd.DataFrame(filas).to_csv(out / "predicciones_externo.csv", index=False, encoding="utf-8-sig")
    muestra = list(ext.ruta[:20])
    res["tiempos"] = [tiempos(ruta, cfg["entrada"], muestra, "/CPU:0")]
    try:
        res["tiempos"].append(tiempos(ruta, cfg["entrada"], muestra, "/GPU:0"))
    except Exception as ex:
        res["tiempos"].append(dict(dispositivo="/GPU:0", error=str(ex)[:200]))
    res["tamano_modelo_mb"] = round(ruta.stat().st_size / 2**20, 1)
    (out / "metricas_final.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "externo"}, ensure_ascii=False))
    x = res["externo"]; print("EXTERNO acc", round(x["accuracy"], 3), "F1", round(x["f1_macro"], 3), x["ic95_f1_macro"],
                              {c: round(v["recall"], 3) for c, v in x["por_clase"].items()}, x["matriz_confusion"])


if __name__ == "__main__":
    main()
