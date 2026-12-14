"""Predicciones de las 4 variantes para fotos reales SIN etiqueta + plantilla de etiquetado.

No inventa etiquetas: la columna clase_real queda VACIA para que la complete una persona.
Uso: python inventario_reales.py <carpeta_fotos> <carpeta_salida_nueva>
"""
import csv, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ORIG, SALIDA = Path(sys.argv[1]), Path(sys.argv[2])
import os  # noqa: E402
SRV = Path(os.environ["UVAS_FASTAPI_DIR"])  # copia local de servicio-ia-uvas
sys.path.insert(0, str(SRV))
from app.preprocessing import encuadrar, procesar_imagen, rgb_from_path  # noqa: E402
META = json.loads((SRV / "models/metadata_modelo_ganador.json").read_text(encoding="utf-8"))
CLASES, TAM, PESO = META["clases"], int(META["tamano_entrada"]), 0.75


def pre(ruta):
    import cv2
    cv2.setNumThreads(1)
    rgb = rgb_from_path(ruta)
    t = time.perf_counter(); gc, mask, d = procesar_imagen(rgb, TAM, "grabcut"); tg = time.perf_counter() - t
    return gc, encuadrar(rgb, TAM), mask.astype(np.uint8), d["estado"], d.get("fraccion_primer_plano"), tg, rgb.shape[1], rgb.shape[0]


def main():
    SALIDA.mkdir(parents=True, exist_ok=False)
    rutas = sorted(str(p) for p in ORIG.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    with Pool(8) as pool:
        r = pool.map(pre, rutas)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    m = tf.keras.models.load_model(str(SRV / "models/modelo_ganador.keras"), compile=False)
    gc = np.stack([x[0] for x in r]).astype(np.float32); sg = np.stack([x[1] for x in r]).astype(np.float32)
    n = len(rutas)
    p = m.predict(np.concatenate([gc, gc[:, :, ::-1], sg, sg[:, :, ::-1]]), batch_size=32, verbose=0)
    P = {"con_grabcut": p[:n], "sin_grabcut": p[2 * n:3 * n],
         "con_grabcut_tta": PESO * p[:n] + (1 - PESO) * p[n:2 * n],
         "sin_grabcut_tta": PESO * p[2 * n:3 * n] + (1 - PESO) * p[3 * n:]}
    with open(SALIDA / "PLANTILLA_ETIQUETADO.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        cab = ["archivo", "clase_real (escribir: Pudricion Alta / Pudricion leve / Sano)", "evaluador", "observaciones"]
        for v in P:
            cab += [f"pred_{v}", f"conf_{v}"] + [f"p_{v}_{c}" for c in CLASES]
        cab += ["coinciden_gc_y_sg", "estado_grabcut", "fraccion_primer_plano", "t_grabcut_s", "ancho", "alto", "ruta"]
        w.writerow(cab)
        for i, ruta in enumerate(rutas):
            fila = [Path(ruta).name, "", "", ""]
            for v in P:
                k = int(P[v][i].argmax()); fila += [CLASES[k], round(float(P[v][i, k]), 4)] + [round(float(x), 4) for x in P[v][i]]
            fila += [P["con_grabcut"][i].argmax() == P["sin_grabcut"][i].argmax(), r[i][3], r[i][4], round(r[i][5], 2), r[i][6], r[i][7], ruta]
            w.writerow(fila)
    np.savez_compressed(SALIDA / "_cache_entradas.npz", gc=gc.astype(np.uint8), sg=sg.astype(np.uint8),
                        mask=np.stack([x[2] for x in r]), y=-np.ones(n, int), **{f"p_{k}": v for k, v in P.items()})
    (SALIDA / "_rutas.json").write_text(json.dumps(rutas), encoding="utf-8")
    acuerdo = float(np.mean(P["con_grabcut"].argmax(1) == P["sin_grabcut"].argmax(1)))
    print(f"{n} fotos. Coincidencia GrabCut vs sin GrabCut: {acuerdo*100:.0f} %")
    for v in P:
        print(v, dict(zip(*np.unique([CLASES[k] for k in P[v].argmax(1)], return_counts=True))))


if __name__ == "__main__":
    main()
